/*!
 * \file quant_update_scatter_def.cpp
 * \brief QuantUpdateScatter 算子定义
 *
 * 支持的数据类型组合（与 aclnnInplaceQuantScatter 文档一致，按此顺序对应 tilingKey 0/1/2/3）：
 *   0: var=INT8, indices=INT32, updates=FLOAT16,  quant_scales=FLOAT32,  quant_zero_points=INT32
 *   1: var=INT8, indices=INT64, updates=FLOAT16,  quant_scales=FLOAT32,  quant_zero_points=INT32
 *   2: var=INT8, indices=INT32, updates=BFLOAT16, quant_scales=BFLOAT16, quant_zero_points=BFLOAT16
 *   3: var=INT8, indices=INT64, updates=BFLOAT16, quant_scales=BFLOAT16, quant_zero_points=BFLOAT16
 */
#include "register/op_def_registry.h"

namespace ops {
class QuantUpdateScatter : public OpDef {
public:
    explicit QuantUpdateScatter(const char* name) : OpDef(name)
    {
        this->Input("var")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("updates")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("quant_scales")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("quant_zero_points")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("var_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("reduce")
            .String();
        this->Attr("axis")
            .AttrType(OPTIONAL)
            .Int(0);
        this->Attr("quant_axis")
            .AttrType(OPTIONAL)
            .Int(1);
        this->Attr("reciprocal_scale")
            .AttrType(OPTIONAL)
            .Bool(0);
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(QuantUpdateScatter);
} // namespace ops
