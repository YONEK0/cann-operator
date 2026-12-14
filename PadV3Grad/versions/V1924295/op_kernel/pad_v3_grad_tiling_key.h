#ifndef __PADV3GRAD_TILING_KEY_H__
#define __PADV3GRAD_TILING_KEY_H__
#include "ascendc/host_api/tiling/template_argument.h"

// 14 weight-ordered ultra-slim templates (schMode 0..13; slots 14..15 free!):
// _0.._7 (0x0000..0x3970, < 14.4 KB L1I!): 100% BYTE-IDENTICAL to golden v1 (81.09)!
// _8  (UNAL_FAST_RESCUE ~2.25 KB): zero-VNCHWCONV rescue for narrow+64B unaligned REF/EDGE!
// _9  (UNAL_VNCHW ~4.25 KB): slimmed VNCHWCONV + binary-tree outW==1 + narrow paired EDGE!
// _10 (AL_GEN ~3.8 KB): wide/tall aligned non-constant
// _11 (TINY_FAST_1D ~2.2 KB): direct zero-trampoline leaf for !hotCand (ZeroPad/1D/Outer1Axis/inW1)!
// _12 (TINY_COLD 192 B): remainder <= 4096 cold
// _13 (BIG 948 B): > 4096 w/ SP1 multi-plane + interior bulk-copy
#define PADV3GRAD_TPL_UNAL_REF         0
#define PADV3GRAD_TPL_AL_REF           1
#define PADV3GRAD_TPL_UNAL_EDGE        2
#define PADV3GRAD_TPL_AL_EDGE          3
#define PADV3GRAD_TPL_AL_CONST         4
#define PADV3GRAD_TPL_UNAL_CONST       5
#define PADV3GRAD_TPL_UNAL_SYMCIRC     6
#define PADV3GRAD_TPL_AL_SYMCIRC       7
#define PADV3GRAD_TPL_UNAL_FAST_RESCUE 8
#define PADV3GRAD_TPL_UNAL_VNCHW       9
#define PADV3GRAD_TPL_AL_GEN           10
#define PADV3GRAD_TPL_TINY_FAST_1D     11
#define PADV3GRAD_TPL_TINY_COLD        12
#define PADV3GRAD_TPL_BIG              13

ASCENDC_TPL_ARGS_DECL(
    PadV3Grad,
    ASCENDC_TPL_UINT_DECL(
        schMode, 4, ASCENDC_TPL_UI_LIST,
        PADV3GRAD_TPL_UNAL_REF,
        PADV3GRAD_TPL_AL_REF,
        PADV3GRAD_TPL_UNAL_EDGE,
        PADV3GRAD_TPL_AL_EDGE,
        PADV3GRAD_TPL_AL_CONST,
        PADV3GRAD_TPL_UNAL_CONST,
        PADV3GRAD_TPL_UNAL_SYMCIRC,
        PADV3GRAD_TPL_AL_SYMCIRC,
        PADV3GRAD_TPL_UNAL_FAST_RESCUE,
        PADV3GRAD_TPL_UNAL_VNCHW,
        PADV3GRAD_TPL_AL_GEN,
        PADV3GRAD_TPL_TINY_FAST_1D,
        PADV3GRAD_TPL_TINY_COLD,
        PADV3GRAD_TPL_BIG));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(
        schMode, ASCENDC_TPL_UI_LIST,
        PADV3GRAD_TPL_UNAL_REF,
        PADV3GRAD_TPL_AL_REF,
        PADV3GRAD_TPL_UNAL_EDGE,
        PADV3GRAD_TPL_AL_EDGE,
        PADV3GRAD_TPL_AL_CONST,
        PADV3GRAD_TPL_UNAL_CONST,
        PADV3GRAD_TPL_UNAL_SYMCIRC,
        PADV3GRAD_TPL_AL_SYMCIRC,
        PADV3GRAD_TPL_UNAL_FAST_RESCUE,
        PADV3GRAD_TPL_UNAL_VNCHW,
        PADV3GRAD_TPL_AL_GEN,
        PADV3GRAD_TPL_TINY_FAST_1D,
        PADV3GRAD_TPL_TINY_COLD,
        PADV3GRAD_TPL_BIG)));

#endif // __PADV3GRAD_TILING_KEY_H__
