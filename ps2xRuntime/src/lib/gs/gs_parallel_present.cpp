// [legendia] GSParallelBackend::Impl: the Vulkan device and the swapchain set up, and a picture presented (with the
// encounters-off icon over it). Taken out of the struct in gs_parallel_backend.cpp; the bodies are unchanged.
#include "gs_parallel_impl.h"
#if PS2X_HAS_PC_RENDERER
#include "pc_copy_vert.h"      // [legendia] the encounters-off icon over the presented frame (present)
#include "overlay_icon_frag.h"
#include "../legendia/encounter_icon.h"
#endif

bool GSParallelBackend::Impl::initDevice()
{
    if (!Vulkan::Context::init_loader(nullptr))
    {
        std::fprintf(stderr, "[gs parallel] no Vulkan loader\n");
        return false;
    }
    context = Util::make_handle<Vulkan::Context>();
    // [legendia] Frame interpolation: the shadow GS's thread is Granite thread index 1.
    {
        const char *r = std::getenv("PS2X_GS_RENDERER");
        pcMode = r && std::strcmp(r, "pc") == 0;
    }
    // [legendia] The PC renderer: index 1 is the texture pack's loader thread (GSPcBackend::SetLoaderThreadIndex).
    context->set_num_thread_indices(pcMode || (legendia_interp::enabled() && !std::getenv("PS2X_INTERP_NOGS")) ? 2u : 1u);
    std::vector<const char *> instanceExt, deviceExt;
#if PS2X_HOST_SDL3
    if (presentWindow)
    {
        platform = std::make_unique<SdlPlatform>(static_cast<SDL_Window *>(presentWindow));
        instanceExt = platform->get_instance_extensions();
        deviceExt = platform->get_device_extensions();
    }
#endif
    // [legendia] The PC renderer without VK_EXT_descriptor_heap: through it, a depth view of its D32S8 images
    // (depth targets with the DATE stencil) sampled as 0 on the RX 7900 XTX (driver 2.0.416, Granite's heap path:
    // the descriptor written from the view's create info); descriptor buffers sample them right, at the same CPU cost
    // (gs_compare, runs/gsdump_song). paraLLEl-GS keeps the heap.
    if (!context->init_instance_and_device(instanceExt.data(), static_cast<uint32_t>(instanceExt.size()), deviceExt.data(),
                                           static_cast<uint32_t>(deviceExt.size()),
                                           Vulkan::CONTEXT_CREATION_ENABLE_PUSH_DESCRIPTOR_BIT |
                                               (pcMode ? 0u : Vulkan::CONTEXT_CREATION_ENABLE_DESCRIPTOR_HEAP_BIT) |
                                               Vulkan::CONTEXT_CREATION_ENABLE_DESCRIPTOR_BUFFER_BIT))
    {
        std::fprintf(stderr, "[gs parallel] cannot create a Vulkan device\n");
        return false;
    }
    if (platform)
    {
        wsi = std::make_unique<Vulkan::WSI>();
        wsi->set_platform(platform.get());
        // The scanout is UNORM; an sRGB backbuffer would re-encode it when blitting (too bright).
        wsi->set_backbuffer_format(Vulkan::BackbufferFormat::UNORM);
        wsi->set_extra_usage_flags(VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        // [legendia] PS2X_GS_PRESENT=fifo|mailbox. FIFO blocks this thread at every present until the display
        // takes the image; the runtime paces the game itself, so that wait only steals time from the next frame.
        {
            const char *mode = std::getenv("PS2X_GS_PRESENT");
            const bool fifo = !mode || std::strcmp(mode, "mailbox") != 0;
            wsi->set_present_mode(fifo ? Vulkan::PresentMode::SyncToVBlank : Vulkan::PresentMode::UnlockedNoTearing);
        }
        if (!wsi->init_from_existing_context(context) || !wsi->init_device() || !wsi->init_surface_swapchain())
        {
            std::fprintf(stderr, "[gs parallel] cannot create the swapchain\n");
            return false;
        }
        device = &wsi->get_device();
        // [legendia] As the headless device: 4 frame contexts, so the CPU can record a frame while the GPU still
        // runs the previous ones (Granite's WSI default of 2 serialises CPU and GPU in heavy scenes, e.g. the field
        // outside Misty Mountains with ~1100 render passes per frame).
        device->init_frame_contexts(4);
    }
    else
    {
        ownDevice = std::make_unique<Vulkan::Device>();
        ownDevice->set_context(*context);
        ownDevice->init_frame_contexts(4);
        device = ownDevice.get();
    }
    // [legendia] PS2X_NO_FRAME_READBACK (measuring): a run without a window does not read each frame back to the CPU
    // (a copy of the whole picture and a wait for the GPU per frame, which a run with a window never does).
    readbackFrames = (!wsi && std::getenv("PS2X_NO_FRAME_READBACK") == nullptr) || std::getenv("PS2X_SCREENSHOT_EVERY") != nullptr;
    loadPipelineCache();
    if (pcMode)
        return initPc();
    ParallelGS::GSOptions opts{};
    if (const char *v = std::getenv("PS2X_GS_SSAA"))
        opts.super_sampling = static_cast<ParallelGS::SuperSampling>(std::atoi(v));
    // [legendia] With a double-resolution scanout, let render-to-texture passes keep their super samples:
    // Legendia blits its frame through a texture before scanout, which otherwise drops back to 1x.
    if (std::getenv("PS2X_GS_HIRES") && std::getenv("PS2X_GS_SSTEX"))
        opts.super_sampled_textures = true;
    // [legendia] Frame interpolation: two paraLLEl-GS instances on one device advance its frame contexts here,
    // once per vsync, after both have flushed (see GSOptions::manual_frame_contexts).
    const bool withShadow = legendia_interp::enabled() && !std::getenv("PS2X_INTERP_NOGS");
    opts.manual_frame_contexts = withShadow;
    iface = std::make_unique<ParallelGS::GSInterface>();
    if (!iface->init(device, opts))
    {
        std::fprintf(stderr, "[gs parallel] paraLLEl-GS init failed\n");
        return false;
    }
    if (withShadow)
    {
        shadow = std::make_unique<ParallelGS::GSInterface>();
        if (!shadow->init(device, opts))
        {
            std::fprintf(stderr, "[gs parallel] shadow paraLLEl-GS init failed, frame interpolation off\n");
            shadow.reset();
        }
    }
    // [legendia] PS2X_GS_PROMOTE=1: paraLLEl-GS's backbuffer promotion hack (scan out the source of an end-of-frame
    // blit instead of the blit's target), so a high-resolution scanout survives games that copy their frame.
    {
        ParallelGS::Hacks hacks{};
        hacks.backbuffer_promotion = std::getenv("PS2X_GS_PROMOTE") != nullptr;
        // [legendia] With the no-interlace patch the game's SCANMSK field copy is never shown, so it must not
        // switch paraLLEl-GS out of progressive (and high-resolution) scanout.
        hacks.ignore_complex_scanmsk = std::getenv("PS2X_PATCH_NOINTERLACE") != nullptr;
        iface->set_hacks(hacks);
        if (shadow)
            shadow->set_hacks(hacks);
    }
    std::fprintf(stderr, "[gs parallel] paraLLEl-GS on %s\n", device->get_gpu_properties().deviceName);
    return true;
}

#if PS2X_HAS_PC_RENDERER
void GSParallelBackend::Impl::drawEncounterIcon(Vulkan::CommandBuffer &cmd, int dx, int dy, int dw, int dh)
{
    const int size = (dh * 42 + 384) / 768, margin = (dh * 18 + 384) / 768;
    if (size < 8)
        return;
    if (!iconProgram)
    {
        Vulkan::ResourceLayout vl{}, fl{};
        fl.output_mask = 0x1u;
        vl.push_constant_size = fl.push_constant_size = 16;
        fl.sets[0].sampled_image_mask = 0x1u;
        fl.sets[0].fp_mask = 0x1u;
        fl.sets[0].meta[0].array_size = 1;
        iconProgram = device->request_program(pc_copy_vert, sizeof(pc_copy_vert), overlay_icon_frag,
                                              sizeof(overlay_icon_frag), &vl, &fl);
        const auto info = Vulkan::ImageCreateInfo::immutable_2d_image(kEncounterIconSize, kEncounterIconSize,
                                                                      VK_FORMAT_R8G8B8A8_UNORM, true);
        const Vulkan::ImageInitialData init{kEncounterIconRgba, 0, 0};
        iconImage = device->create_image(info, &init);
    }
    if (!iconProgram || !iconImage)
        return;
    const int x = dx + dw - margin - size, y = dy + margin;
    Vulkan::RenderPassInfo rp{};
    rp.num_color_attachments = 1;
    rp.color_attachments[0] = &device->get_swapchain_view();
    rp.load_attachments = 0x1u;
    rp.store_attachments = 0x1u;
    cmd.begin_render_pass(rp);
    cmd.set_opaque_state();
    cmd.set_program(iconProgram);
    cmd.set_cull_mode(VK_CULL_MODE_NONE);
    cmd.set_depth_test(false, false);
    cmd.set_blend_enable(true);
    cmd.set_blend_factors(VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                          VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
    cmd.set_blend_op(VK_BLEND_OP_ADD);
    cmd.set_scissor({{x, y}, {static_cast<uint32_t>(size), static_cast<uint32_t>(size)}});
    cmd.set_texture(0, 0, iconImage->get_view(), Vulkan::StockSampler::TrilinearClamp);
    const float push[4] = {static_cast<float>(x), static_cast<float>(y), 1.0f / static_cast<float>(size),
                           1.0f / static_cast<float>(size)};
    cmd.push_constants(push, 0, sizeof(push));
    cmd.draw(3);
    cmd.end_render_pass();
}
#endif

// The scanout to the swapchain: cleared, then blitted at the TV picture's aspect, centred. Every mode fills the TV
// picture (the GS spreads DISPLAY.DW over the full TV width whatever MAGH says).
void GSParallelBackend::Impl::present(const Vulkan::Image &image)
{
#if PS2X_HOST_SDL3
    static_cast<SdlPlatform *>(platform.get())->checkResize();
#endif
    if (!wsi->begin_frame())
        return;
    auto cmd = device->request_command_buffer();
    const Vulkan::Image &target = device->get_swapchain_view().get_image();
    cmd->image_barrier(target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, 0, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkClearValue black{};
    cmd->clear_image(target, black);
    cmd->image_barrier(target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    const float tw = static_cast<float>(target.get_width());
    const float th = static_cast<float>(target.get_height());
    // [legendia] The frame fills the TV picture: 4:3, or 16:9 with legendia.ini [graphics] widescreen = 1 (the game
    // then renders 16:9 into the same frame; PCSX2's gsaspectratio=4:3 / 16:9). Square pixels (640x448 = 1.43)
    // left bars on a 16:9 screen and made the minimap's circle wider than tall.
    static const bool s_widescreen = std::getenv("PS2X_PATCH_WIDESCREEN") != nullptr;
    float aspect = s_widescreen ? 16.0f / 9.0f : 4.0f / 3.0f;
    const int iw = static_cast<int>(image.get_width());
    const int ih = static_cast<int>(image.get_height());
    int sx0 = 0, sy0 = 0, sx1 = iw, sy1 = ih;
    // [legendia] legendia.ini [graphics] fmv_aspect, with widescreen: the movies (MOVIE.AFS, all 22 coded 640x320,
    // about 1.85:1) were made for a 4:3 TV and sit letterboxed in a 640x448 frame, so the 16:9 picture stretches
    // them sideways. 4:3 shows the movie frame as on a 4:3 TV (bars at the sides); fill shows the picture band
    // (lines 68-380 of 448; the coded picture's 4 outer lines carry block-edge grey) over the whole 16:9 screen,
    // cutting about 3.6 % off each side (the band is 1.91:1). A movie: the IPU decoded within the last half second
    // and the frame is 640 wide (the game's own frames are 512 wide). stretch (default) keeps the 16:9 stretch.
    // A letterboxed still picture (the PC renderer, Impl::letterboxPicture): 4:3 shows the frame as on a 4:3 TV;
    // fill is done where the picture is drawn.
    extern std::atomic<int> g_legendiaPicturePresents;
    const int picture = g_legendiaPicturePresents.load(std::memory_order_relaxed);
    if (picture > 0)
        g_legendiaPicturePresents.fetch_sub(1, std::memory_order_relaxed);
    if (s_widescreen && picture > 0 && fmvAspect == FmvAspect::Classic && !(frameIsMovie && iw * 4 > ih * 5))
        aspect = 4.0f / 3.0f;
    if (s_widescreen && frameIsMovie && fmvAspect != FmvAspect::Stretch && iw * 4 > ih * 5)
    {
        if (fmvAspect == FmvAspect::Classic)
            aspect = 4.0f / 3.0f;
        else
        {
            sy0 = (ih * 68 + 224) / 448;
            sy1 = (ih * 380 + 224) / 448;
            const float bandAspect = (4.0f / 3.0f) * static_cast<float>(ih) / static_cast<float>(sy1 - sy0);
            const int keepW = std::min(iw, static_cast<int>(static_cast<float>(iw) * aspect / bandAspect + 0.5f));
            sx0 = (iw - keepW) / 2;
            sx1 = sx0 + keepW;
        }
    }
    const float fitW = std::min(tw, th * aspect);
    const int dw = std::max(1, static_cast<int>(fitW + 0.5f));
    const int dh = std::max(1, static_cast<int>(fitW / aspect + 0.5f));
    const int dx = (static_cast<int>(tw) - dw) / 2;
    const int dy = (static_cast<int>(th) - dh) / 2;
    cmd->blit_image(target, image, {dx, dy, 0}, {dw, dh, 1}, {sx0, sy0, 0}, {sx1 - sx0, sy1 - sy0, 1}, 0, 0, 0, 0, 1,
                    VK_FILTER_LINEAR);
#if PS2X_HAS_PC_RENDERER
    extern bool legendiaEncounterIconVisible();
    const bool icon = legendiaEncounterIconVisible();
#else
    const bool icon = false;
#endif
    // (With the icon, its pass loads the swapchain image in the swapchain's layout: the blit is made visible to it.)
    cmd->image_barrier(target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       icon ? VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT : VK_PIPELINE_STAGE_2_NONE,
                       icon ? (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) : 0);
#if PS2X_HAS_PC_RENDERER
    if (icon)
        drawEncounterIcon(*cmd, dx, dy, dw, dh);
#endif
    cmd->swapchain_touch_in_stages(icon ? (VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)
                                        : VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT);
    device->submit(cmd);
    wsi->end_frame();
    {
        // [legendia] PS2X_PERF_LOG: the longest time between two presents and the presents later than 25 ms after
        // the one before (a frame shown twice: a hitch), per report window (ps2_runtime.cpp reads and resets).
        static std::chrono::steady_clock::time_point s_lastPresent{};
        const auto now = std::chrono::steady_clock::now();
        if (s_lastPresent.time_since_epoch().count() != 0)
        {
            const uint64_t us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(now - s_lastPresent).count());
            uint64_t m = g_legendiaPresentMaxUs.load(std::memory_order_relaxed);
            while (us > m && !g_legendiaPresentMaxUs.compare_exchange_weak(m, us, std::memory_order_relaxed))
            {
            }
            // (Debug PS2X_LATE_PRESENT_US=<us>: the log line from that gap on; the count stays at 25 ms.)
            static const uint64_t s_logUs = std::getenv("PS2X_LATE_PRESENT_US") ? std::strtoull(std::getenv("PS2X_LATE_PRESENT_US"), nullptr, 10) : 25000u;
            if (us > 25000u)
                g_legendiaPresentLate.fetch_add(1, std::memory_order_relaxed);
            if (us > s_logUs)
            {
                static const bool s_perfLog = std::getenv("PS2X_PERF_LOG") != nullptr;
                if (s_perfLog)
                {
                    extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
                    std::fprintf(stderr, "[perf] late present: %.1f ms after the one before, vblank %llu\n", 1e-3 * static_cast<double>(us),
                                 static_cast<unsigned long long>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed)));
                }
            }
        }
        s_lastPresent = now;
    }
}
