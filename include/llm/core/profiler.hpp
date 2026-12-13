#pragma once

#ifdef LLM_ENABLE_NVTX
#include <nvtx3/nvtx3.hpp>

#define LLM_PROFILE_FUNCTION() NVTX3_FUNC_RANGE()
#define LLM_PROFILE_SCOPE(name)         \
    nvtx3::scoped_range profile_range { \
        name                            \
    }

#else

#define LLM_PROFILE_FUNCTION() ((void)0)
#define LLM_PROFILE_SCOPE(name) ((void)0)

#endif
