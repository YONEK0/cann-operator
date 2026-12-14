/*!
 * \file concat_d_def.cpp
 * \brief ConcatD 算子定义（11 dtype 折叠为单二进制）
 */
#include "register/op_def_registry.h"
#include <vector>

namespace ops {
class ConcatD : public OpDef {
public:
    explicit ConcatD(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> dtypes = {
            ge::DT_FLOAT16,
            ge::DT_FLOAT,
            ge::DT_BF16,
            ge::DT_INT8,
            ge::DT_INT16,
            ge::DT_INT32,
            ge::DT_INT64,
            ge::DT_UINT8,
            ge::DT_UINT16,
            ge::DT_UINT32,
            ge::DT_UINT64
        };
        const std::vector<ge::DataType> binQuery(dtypes.size(), ge::DT_FLOAT);
        const std::vector<ge::Format> nd(dtypes.size(), ge::FORMAT_ND);
        this->Input("input_values")
            .ParamType(DYNAMIC)
            .DataType(dtypes)
            .DataTypeForBinQuery(binQuery)
            .Format(nd)
            .UnknownShapeFormat(nd)
            .AutoContiguous();
        this->Output("output_data")
            .ParamType(REQUIRED)
            .DataType(dtypes)
            .DataTypeForBinQuery(binQuery)
            .Format(nd)
            .UnknownShapeFormat(nd)
            .AutoContiguous();
        this->Attr("concat_dim")
            .Int();
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(ConcatD);
} // namespace ops
