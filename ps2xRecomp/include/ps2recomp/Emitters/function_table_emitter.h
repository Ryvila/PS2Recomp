#ifndef PS2RECOMP_FUNCTION_TABLE_EMITTER_H
#define PS2RECOMP_FUNCTION_TABLE_EMITTER_H

#include <cstdint>
#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ps2recomp
{
    struct Function;
    class CodeGenerator;

    class FunctionTableEmitter
    {
    public:
        explicit FunctionTableEmitter(CodeGenerator &codeGenerator);

        std::string emit(const std::vector<Function> &functions, const std::map<uint32_t, std::string> &stubs);
        // [legendia] The table's entries (address, function name), sorted, exactly as emit registers them; with
        // recompiledNames, the names of the recompiled (not stub, not skipped) functions among them.
        std::vector<std::pair<uint32_t, std::string>> computeEntries(const std::vector<Function> &functions,
                                                                     std::unordered_set<std::string> *recompiledNames);

    private:
        CodeGenerator &m_codeGenerator;
    };
}

#endif // PS2RECOMP_FUNCTION_TABLE_EMITTER_H
