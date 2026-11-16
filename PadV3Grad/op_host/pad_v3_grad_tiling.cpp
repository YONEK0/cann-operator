#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/pad_v3_grad_tiling_data.h"
#include "../op_kernel/pad_v3_grad_tiling_key.h"
namespace optiling {
static ge::graphStatus PadV3GradTilingFunc(gert::TilingContext* context) {
    auto* t=context->GetTilingData<PadV3GradTilingData>();
    const auto* xs=context->GetInputShape(0);
    const auto* ys=context->GetOutputShape(0);
    const auto* ps=context->GetInputShape(1);
    const auto* xd=context->GetInputDesc(0);
    const auto* pd=context->GetInputDesc(1);
    const auto* yd=context->GetOutputDesc(0);
    if (!t||!xs||!ys||!ps||!xd||!pd||!yd||!context->GetPlatformInfo()) return ge::GRAPH_FAILED;
    const auto& x=xs->GetStorageShape();
    const auto& y=ys->GetStorageShape();
    const size_t rank=x.GetDimNum();
    if (rank<1||rank>8||rank!=y.GetDimNum()||
        ps->GetStorageShape().GetShapeSize()!=static_cast<int64_t>(rank*2)||
        (xd->GetDataType()!=ge::DT_FLOAT16 && xd->GetDataType()!=ge::DT_FLOAT && xd->GetDataType()!=ge::DT_BF16)||
        (pd->GetDataType()!=ge::DT_INT32 && pd->GetDataType()!=ge::DT_INT64)||
        yd->GetDataType()!=xd->GetDataType()) return ge::GRAPH_FAILED;
    *t={}; t->rank=rank; t->contiguous=1;
    const auto* attrs=context->GetAttrs();
    if (attrs) {
        const char* mode=attrs->GetAttrPointer<char>(0);
        const bool* contiguous=attrs->GetAttrPointer<bool>(1);
        if (mode && std::strcmp(mode,"reflect")!=0) {
            if (std::strcmp(mode,"edge")==0 || std::strcmp(mode,"replicate")==0) t->mode=1;
            else if (std::strcmp(mode,"symmetric")==0) t->mode=2;
            else if (std::strcmp(mode,"circular")==0) t->mode=3;
            else if (std::strcmp(mode,"constant")==0) t->mode=4;
            else return ge::GRAPH_FAILED;
        }
        if (contiguous) t->contiguous=*contiguous;
    }
    int64_t ni=1,no=1;
    for (size_t i=rank;i>0;--i) {
        const size_t d=i-1;
        const int64_t in=x.GetDim(d),out=y.GetDim(d);
        if (in<0||out<0||in>std::numeric_limits<int64_t>::max()/std::max<int64_t>(ni,1)||
            out>std::numeric_limits<int64_t>::max()/std::max<int64_t>(no,1)||
            out>0x1fffffffffffffffLL||in>0x1fffffffffffffffLL) return ge::GRAPH_FAILED;
        t->inputShape[d]=in; t->outputShape[d]=out; t->inputStride[d]=ni;
        ni*=in; no*=out;
    }
    t->inputNum=ni; t->totalNum=no;
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t available=platform.GetCoreNumAiv();
    uint64_t ubSize=0; platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB,ubSize);
    if (!available||ubSize<16384) return ge::GRAPH_FAILED;
    const int64_t groups=no/256+(no%256!=0);
    int64_t cores=std::min<int64_t>(available,std::max<int64_t>(1,groups));
    t->algorithm=ubSize>=184320?5:0;
    const int64_t width=t->inputShape[rank-1],outWidth=t->outputShape[rank-1];
    if(t->algorithm==5 && t->mode<4 && no>0 && no<=8192 && ni>0 &&
        width>0 && width<=4096 && outWidth>0 && outWidth<=4096) {
        const int64_t elementsPerBlock=xd->GetDataType()==ge::DT_FLOAT?8:16;
        int64_t a=elementsPerBlock,b=outWidth;
        while(b) { const int64_t rem=a%b; a=b; b=rem; }
        const int64_t rowAlign=elementsPerBlock/a,rows=no/outWidth;
        const int64_t rowGroups=rows/rowAlign+(rows%rowAlign!=0);
        bool shapeChanged=false;
        for(size_t d=0;d<rank;++d) shapeChanged=shapeChanged || t->inputShape[d]!=t->outputShape[d];
        if(shapeChanged && rows>=16 && cores<available && rowGroups>cores) {
            const int64_t nextCores=std::min<int64_t>(available,rowGroups);
            int64_t nextRows=rows/nextCores+(rows%nextCores!=0);
            nextRows=(nextRows/rowAlign+(nextRows%rowAlign!=0))*rowAlign;
            const int64_t previousRows=rows/cores+(rows%cores!=0);
            // Periodic modes only enter the newly measured narrow-row region,
            // and must save at least one complete aligned output row group.
            if(t->mode<2 || (outWidth<=16 && previousRows>=nextRows+rowAlign)) {
                cores=nextCores;
                t->algorithm=6;
            }
        }
    }
    t->blockFactor=(groups/cores+(groups%cores!=0))*256;
    context->SetBlockDim(static_cast<uint32_t>(cores));
    context->SetTilingKey(GET_TPL_TILING_KEY(rank==2 && (t->mode==2 || t->mode==3)?t->mode+10:(rank==4?t->mode+5:t->mode)));
    auto* ws=context->GetWorkspaceSizes(1);
    if (!ws) return ge::GRAPH_FAILED;
    ws[0]=0; return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForPadV3Grad(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
struct PadV3GradCompileInfo {};
IMPL_OP_OPTILING(PadV3Grad).Tiling(PadV3GradTilingFunc)
    .TilingParse<PadV3GradCompileInfo>(TilingParseForPadV3Grad);
}
