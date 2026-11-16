/*!
 * \file layer_norm_v3_def.cpp
 * \brief LayerNormV3 operator definition.
 */
#include <vector>
#include "register/op_def_registry.h"

namespace ops {
class LayerNormV3 : public OpDef {
public:
    explicit LayerNormV3(const char* name) : OpDef(name)
    {
        struct TypePair {
            ge::DataType x;
            ge::DataType affine;
        };
        const TypePair types[] = {
            {ge::DT_FLOAT, ge::DT_FLOAT},
            {ge::DT_FLOAT16, ge::DT_FLOAT16},
            {ge::DT_BF16, ge::DT_BF16},
            {ge::DT_FLOAT16, ge::DT_FLOAT},
            {ge::DT_BF16, ge::DT_FLOAT},
        };
        std::vector<ge::DataType> xTypes;
        std::vector<ge::DataType> affineTypes;
        std::vector<ge::Format> xFormats;
        std::vector<ge::Format> affineFormats;
        for (ge::Format format : {ge::FORMAT_ND, ge::FORMAT_NCHW, ge::FORMAT_NHWC,
                                  ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_NZ}) {
            for (const auto& type : types) {
                // The legacy NZ path keeps the affine and statistics tensors in ND.
                if (format == ge::FORMAT_FRACTAL_NZ && type.x != type.affine) {
                    continue;
                }
                xTypes.push_back(type.x);
                affineTypes.push_back(type.affine);
                xFormats.push_back(format);
                affineFormats.push_back(format == ge::FORMAT_FRACTAL_NZ ? ge::FORMAT_ND : format);
            }
        }

        this->Input("x").ParamType(REQUIRED).DataType(xTypes)
            .Format(xFormats).UnknownShapeFormat(xFormats).AutoContiguous();
        this->Input("gamma").ParamType(REQUIRED).DataType(affineTypes)
            .Format(affineFormats).UnknownShapeFormat(affineFormats).AutoContiguous();
        this->Input("beta").ParamType(REQUIRED).DataType(affineTypes)
            .Format(affineFormats).UnknownShapeFormat(affineFormats).AutoContiguous();
        this->Output("y").ParamType(REQUIRED).DataType(xTypes)
            .Format(xFormats).UnknownShapeFormat(xFormats).AutoContiguous();
        this->Output("mean").ParamType(OPTIONAL).DataType(xTypes)
            .Format(affineFormats).UnknownShapeFormat(affineFormats).AutoContiguous();
        this->Output("rstd").ParamType(OPTIONAL).DataType(xTypes)
            .Format(affineFormats).UnknownShapeFormat(affineFormats).AutoContiguous();

        this->Attr("begin_norm_axis").Int();
        this->Attr("begin_params_axis").Int();
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-5f);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(LayerNormV3);
}  // namespace ops
