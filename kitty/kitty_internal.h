#ifndef KITTY_INTERNAL_H
#define KITTY_INTERNAL_H

/*
 * Shared internals for kitty_quant.cpp and kitty_dequant.cpp. Not public, not
 * installed, not needed by callers.
 */

#include "kitty_format.h"

#include <cfenv>

namespace kitty {
namespace internal {

inline void set_error(Error* err, Status code, int32_t group = -1,
                      int32_t channel = -1, int32_t slot = -1) {
    if (!err) return;
    err->code = code;
    err->group = group;
    err->channel = channel;
    err->slot = slot;
}

/* The format is binary32 round-to-nearest-even after every named operation.
 * Nothing in this library can control what the caller did to the FP
 * environment, so encode and decode verify it on entry: save the mode, force
 * RNE, confirm that the target actually reports RNE, and reject (rather than
 * silently proceeding) when the caller's mode was something else. The caller's
 * mode is restored before returning the error.
 *
 * Flush-to-zero / denormals-are-zero is not detectable from portable C++; a host
 * with either enabled is out of contract (see kitty_format.h). */
inline Status check_fp_env() {
    const int saved = std::fegetround();
    if (saved < 0) return ERR_UNSUPPORTED_FPENV;
    if (std::fesetround(FE_TONEAREST) != 0) {
        std::fesetround(saved);
        return ERR_UNSUPPORTED_FPENV;
    }
    const int now = std::fegetround();
    if (now != FE_TONEAREST) {
        std::fesetround(saved);
        return ERR_UNSUPPORTED_FPENV;
    }
    if (saved != FE_TONEAREST) {
        std::fesetround(saved); /* do not mutate the caller's environment */
        return ERR_UNSUPPORTED_FPENV;
    }
    return OK;
}

} /* namespace internal */
} /* namespace kitty */

#endif /* KITTY_INTERNAL_H */
