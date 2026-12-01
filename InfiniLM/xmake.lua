local pybind11_include = os.getenv("INFINILM_PYBIND11_INCLUDE")
local python_include = os.getenv("INFINILM_PYTHON_INCLUDE")

if not pybind11_include then
    add_requires("pybind11")
end

set_toolchains("gcc")

option("cxx11-abi")
    set_default(nil)
    set_showmenu(true)
    set_description("Set _GLIBCXX_USE_CXX11_ABI to match the installed InfiniCore")
    set_values("0", "1")
option_end()

local cxx11_abi = os.getenv("INFINILM_CXX11_ABI") or get_config("cxx11-abi")
if cxx11_abi and cxx11_abi ~= "" then
    if cxx11_abi ~= "0" and cxx11_abi ~= "1" then
        raise("INFINILM_CXX11_ABI must be 0 or 1")
    end
    add_defines("_GLIBCXX_USE_CXX11_ABI=" .. cxx11_abi)
end

-- Add spdlog from third_party directory
add_includedirs("third_party/spdlog/include")
add_includedirs("third_party/json/single_include/")

target("_infinilm")
    if pybind11_include then
        add_includedirs(pybind11_include, { public = true })
    else
        add_packages("pybind11")
    end
    if python_include then
        add_includedirs(python_include, { public = true })
    end
    set_default(false)
    add_rules("python.module", {soabi = true})
    set_languages("cxx17")
    set_kind("shared")

    local INFINI_ROOT = os.getenv("INFINI_ROOT") or (os.getenv(is_host("windows") and "HOMEPATH" or "HOME") .. "/.infini")

    -- add_includedirs("csrc", { public = false })
    -- add_includedirs("csrc/pybind11", { public = false })
    -- The paired H3 source build supplies headers from the Core checkout so
    -- repeated installation cannot invalidate every LM translation unit.
    -- Standalone InfiniLM keeps the installed SDK as its default.
    local infinicore_include = os.getenv("INFINILM_INFINICORE_INCLUDE")
    if infinicore_include and infinicore_include ~= "" then
        infinicore_include = path.absolute(infinicore_include)
        if not os.isfile(path.join(infinicore_include, "infinicore.hpp"))
            or not os.isfile(path.join(infinicore_include, "infiniop.h")) then
            raise("INFINILM_INFINICORE_INCLUDE must contain the matching Core public headers")
        end
    else
        infinicore_include = path.join(INFINI_ROOT, "include")
    end
    add_includedirs(infinicore_include, { public = true })
    -- spdlog is already included globally via add_includedirs at the top

    add_linkdirs(INFINI_ROOT.."/lib")
    add_links("infinicore_cpp_api", "infiniop", "infinirt", "infiniccl")

    -- H3 needs its DiT and the complete Qwen3-VL condition encoder,
    -- including Qwen35's shared vision implementation. Other model
    -- registrars can be omitted without changing either loaded model.
    if os.getenv("INFINILM_H3_ONLY") == "1" then
        for _, sourcefile in ipairs(os.files("csrc/**.cpp")) do
            local relative = path.relative(path.absolute(sourcefile), os.projectdir()):gsub("\\", "/")
            local model = relative:match("^csrc/models/([^/]+)/")
            if not model or model == "minimax_h3" or model == "qwen3_vl"
                or relative == "csrc/models/qwen3_5/qwen3_5_vision.cpp" then
                add_files(sourcefile)
            end
        end
    else
        add_files("csrc/**.cpp")
    end
    add_files("csrc/**.cc")

    set_installdir("python/infinilm")
target_end()
