#include "register/op_def_registry.h"
#include <vector>

namespace ops {
class StridedSliceGrad : public OpDef {
public:
    explicit StridedSliceGrad(const char* name) : OpDef(name)
    {
        // All 4 index inputs support independent int32/int64 combinations; map bin query to int32 (1 binary!).
        for (const char* input : {"shape", "begin", "end", "strides"}) {
            this->Input(input)
                .ParamType(REQUIRED)
                .DataTypeList({ge::DT_INT32, ge::DT_INT64})
                .DataTypeForBinQuery({ge::DT_INT32, ge::DT_INT32})
                .FormatList({ge::FORMAT_ND})
                .AutoContiguous();
        }
        // All 14 data dtypes supported via raw element byte-width (1/2/4/8 B); map bin query to float (1 binary!).
        const std::vector<ge::DataType> gradients = {
            ge::DT_BF16,      ge::DT_FLOAT16, ge::DT_FLOAT,     ge::DT_INT64,     ge::DT_UINT64,
            ge::DT_INT32,     ge::DT_UINT32,  ge::DT_INT16,     ge::DT_UINT16,    ge::DT_INT8,
            ge::DT_UINT8,     ge::DT_DOUBLE,  ge::DT_COMPLEX32, ge::DT_COMPLEX64};
        const std::vector<ge::DataType> binQuery(gradients.size(), ge::DT_FLOAT);
        const std::vector<ge::Format> nd(gradients.size(), ge::FORMAT_ND);
        this->Input("dy")
            .ParamType(REQUIRED)
            .DataType(gradients)
            .DataTypeForBinQuery(binQuery)
            .Format(nd)
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(gradients)
            .DataTypeForBinQuery(binQuery)
            .Format(nd)
            .AutoContiguous();
        this->Attr("begin_mask")
            .AttrType(OPTIONAL)
            .Int(0);
        this->Attr("end_mask")
            .AttrType(OPTIONAL)
            .Int(0);
        this->Attr("ellipsis_mask")
            .AttrType(OPTIONAL)
            .Int(0);
        this->Attr("new_axis_mask")
            .AttrType(OPTIONAL)
            .Int(0);
        this->Attr("shrink_axis_mask")
            .AttrType(OPTIONAL)
            .Int(0);
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(StridedSliceGrad);
} // namespace ops
