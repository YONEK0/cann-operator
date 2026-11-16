#include "register/op_def_registry.h"
namespace ops {
class PadV3Grad : public OpDef {
public:
    explicit PadV3Grad(const char* name) : OpDef(name) {
        // Independent paddings types need all six complete signatures.
        this->Input("x").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16,ge::DT_FLOAT16,ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_BF16,ge::DT_BF16})
            .Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("paddings").ParamType(REQUIRED)
            .DataType({ge::DT_INT32,ge::DT_INT64,ge::DT_INT32,ge::DT_INT64,ge::DT_INT32,ge::DT_INT64})
            .Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16,ge::DT_FLOAT16,ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_BF16,ge::DT_BF16})
            .Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("mode").AttrType(OPTIONAL).String("reflect");
        this->Attr("paddings_contiguous").AttrType(OPTIONAL).Bool(true);
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(PadV3Grad);
}
