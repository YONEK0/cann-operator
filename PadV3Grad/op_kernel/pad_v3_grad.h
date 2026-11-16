#ifndef PADV3GRAD_H
#define PADV3GRAD_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "pad_v3_grad_tiling_data.h"
#include "pad_v3_grad_tiling_key.h"
#include <type_traits>
namespace NsPadV3Grad {
using namespace AscendC;
struct InverseAxis {
    int64_t first[2],count[2],step;
    __aicore__ inline int64_t Size() const { return count[0]+count[1]; }
    __aicore__ inline int64_t At(int64_t k) const {
        return k<count[0]?first[0]+k*step:first[1]+(k-count[0])*step;
    }
};
template <typename T,typename P,uint32_t SpecKey>
class PadV3Grad {
public:
    __aicore__ inline void Init(GM_ADDR x,GM_ADDR pads,GM_ADDR y,const PadV3GradTilingData* td) {
        td_=td; x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x),td->inputNum);
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y),td->totalNum);
        pipe_.InitBuffer(padsBuf_,128);
        pipe_.InitBuffer(cacheBuf_,1024*sizeof(T));
        pipe_.InitBuffer(outBuf_,256*sizeof(T));
        auto local=padsBuf_.Get<P>();
        GlobalTensor<P> gm; gm.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(pads),2*RankValue());
        DataCopyExtParams cp{1,static_cast<uint32_t>(2*RankValue()*sizeof(P)),0,0,0};
        DataCopyPadExtParams<P> pp{false,0,0,0};
        DataCopyPad(local,gm,cp,pp);
        SetFlag<HardEvent::MTE2_S>(0); WaitFlag<HardEvent::MTE2_S>(0);
        valid_=true;
        if constexpr(Mode==4) crop_=true;
        for (uint32_t d=0;d<RankValue();++d) {
            const uint32_t a=td->contiguous?2*d:d,b=td->contiguous?a+1:d+RankValue();
            front_[d]=static_cast<int64_t>(local.GetValue(a));
            const int64_t back=static_cast<int64_t>(local.GetValue(b)),lim=0x1fffffffffffffffLL;
            if constexpr(Mode==4) crop_=crop_ && front_[d]>=0 && back>=0;
            if (front_[d]<-lim||front_[d]>lim||back<-lim||back>lim||
                td->inputShape[d]-front_[d]-back!=td->outputShape[d]) valid_=false;
        }
    }
    __aicore__ inline void Process() {
        if (!valid_ || !td_->totalNum) return;
        bool identity=td_->inputNum==td_->totalNum;
        for(uint32_t d=0;d<RankValue();++d)
            identity=identity && front_[d]==0 && td_->inputShape[d]==td_->outputShape[d];
        if(td_->algorithm>=2 && identity) { CopyIdentity(); return; }
        if constexpr(Mode==4) { if(crop_ && ConstantCrop()) return; }
        if constexpr(Mode==4) { if(ConstantNegative()) return; }
        if(td_->algorithm && td_->inputNum && WidePeriodic()) return;
        if(td_->algorithm>=4 && td_->inputNum && WideRows()) return;
        if (td_->algorithm && td_->inputNum && td_->inputShape[RankValue()-1]<=4096 &&
            td_->outputShape[RankValue()-1]<=4096 && RowVectors()) return;
        Generic();
    }
private:
    static constexpr uint32_t Mode=SpecKey>=10?SpecKey-10:(SpecKey>=5?SpecKey-5:SpecKey);
    __aicore__ inline uint32_t RankValue() const {
        if constexpr(SpecKey>=10) return 2;
        if constexpr(SpecKey>=5) return 4;
        else return td_->rank;
    }
    __aicore__ inline bool ConstantCrop() {
        // One changed dimension together with its unchanged suffix forms one
        // contiguous source span. Positive padding is checked before this call.
        int64_t contiguousSpan=td_->outputShape[RankValue()-1];
        for(int32_t d=static_cast<int32_t>(RankValue())-1;d>0;--d) {
            if(front_[d]!=0 || td_->inputShape[d]!=td_->outputShape[d]) break;
            contiguousSpan*=td_->outputShape[d-1];
        }
        // Positive constant padding has exactly one contributing input element.
        // Negative padding, including zero-filled output regions, keeps its fallback.
        const int64_t begin=static_cast<int64_t>(GetBlockIdx())*td_->blockFactor;
        int64_t end=begin+td_->blockFactor; if(end>td_->totalNum) end=td_->totalNum;
        auto raw=cacheBuf_.Get<T>();
        const auto copyReady=pipe_.FetchEventID<HardEvent::MTE2_MTE3>();
        const auto bufferFree=pipe_.FetchEventID<HardEvent::MTE3_MTE2>();
        const auto finalStore=pipe_.FetchEventID<HardEvent::MTE3_S>();
        for(int64_t base=begin;base<end;) {
            if(base!=begin) { SetFlag<HardEvent::MTE3_MTE2>(bufferFree); WaitFlag<HardEvent::MTE3_MTE2>(bufferFree); }
            int64_t flat=base,offset=0,lastQ=0;
            for(int32_t d=static_cast<int32_t>(RankValue())-1;d>=0;--d) {
                const int64_t q=flat%td_->outputShape[d];flat/=td_->outputShape[d];
                if(d==static_cast<int32_t>(RankValue())-1) lastQ=q;
                offset+=(q+front_[d])*td_->inputStride[d];
            }
            int64_t n=contiguousSpan-base%contiguousSpan;
            if(n>end-base) n=end-base; if(n>1024) n=1024;
            DataCopyExtParams cp{1,static_cast<uint32_t>(n*sizeof(T)),0,0,0};
            DataCopyPadExtParams<T> pp{false,0,0,0};
            DataCopyPad(raw,x_[offset],cp,pp);
            SetFlag<HardEvent::MTE2_MTE3>(copyReady); WaitFlag<HardEvent::MTE2_MTE3>(copyReady);
            DataCopyPad(y_[base],raw,cp);
            base+=n;
        }
        if(begin<end) { SetFlag<HardEvent::MTE3_S>(finalStore); WaitFlag<HardEvent::MTE3_S>(finalStore); }
        return true;
    }
    __aicore__ inline bool ConstantNegative() {
        bool negative=false;
        for(uint32_t d=0;d<RankValue();++d)
            negative=negative || front_[d]<0 || td_->inputShape[d]-td_->outputShape[d]-front_[d]<0;
        if(!negative) return false;
        const uint32_t last=RankValue()-1;
        const int64_t begin=static_cast<int64_t>(GetBlockIdx())*td_->blockFactor;
        int64_t end=begin+td_->blockFactor; if(end>td_->totalNum) end=td_->totalNum;
        auto raw=cacheBuf_.Get<T>();
        const auto loadReady=pipe_.FetchEventID<HardEvent::MTE2_MTE3>();
        const auto zeroReady=pipe_.FetchEventID<HardEvent::V_MTE3>();
        const auto loadFree=pipe_.FetchEventID<HardEvent::MTE3_MTE2>();
        const auto zeroFree=pipe_.FetchEventID<HardEvent::MTE3_V>();
        const auto finalStore=pipe_.FetchEventID<HardEvent::MTE3_S>();
        for(int64_t base=begin;base<end;) {
            int64_t flat=base,lastQ=flat%td_->outputShape[last]; flat/=td_->outputShape[last];
            int64_t offset=0; bool valid=true;
            for(int32_t d=static_cast<int32_t>(last)-1;d>=0;--d) {
                const int64_t q=flat%td_->outputShape[d]; flat/=td_->outputShape[d];
                const int64_t p=q+front_[d];
                if(p<0 || p>=td_->inputShape[d]) valid=false;
                else offset+=p*td_->inputStride[d];
            }
            int64_t n=td_->outputShape[last]-lastQ;
            if(n>end-base) n=end-base; if(n>1024) n=1024;
            const int64_t sourceQ=lastQ+front_[last];
            if(valid && sourceQ<0) { if(n>-sourceQ) n=-sourceQ; valid=false; }
            else if(valid && sourceQ>=td_->inputShape[last]) valid=false;
            else if(valid) { if(n>td_->inputShape[last]-sourceQ) n=td_->inputShape[last]-sourceQ; offset+=sourceQ; }
            DataCopyExtParams cp{1,static_cast<uint32_t>(n*sizeof(T)),0,0,0};
            if(valid) {
                if(base!=begin) { SetFlag<HardEvent::MTE3_MTE2>(loadFree); WaitFlag<HardEvent::MTE3_MTE2>(loadFree); }
                DataCopyPadExtParams<T> pp{false,0,0,0};
                DataCopyPad(raw,x_[offset],cp,pp);
                SetFlag<HardEvent::MTE2_MTE3>(loadReady); WaitFlag<HardEvent::MTE2_MTE3>(loadReady);
            } else {
                if(base!=begin) { SetFlag<HardEvent::MTE3_V>(zeroFree); WaitFlag<HardEvent::MTE3_V>(zeroFree); }
                // All-bits-zero is +0 in every supported dtype. Rounding the
                // float count touches at most one extra half inside the buffer.
                Duplicate(raw.template ReinterpretCast<float>(),0.0f,static_cast<uint32_t>((n*sizeof(T)+3)/4));
                SetFlag<HardEvent::V_MTE3>(zeroReady); WaitFlag<HardEvent::V_MTE3>(zeroReady);
            }
            DataCopyPad(y_[base],raw,cp); base+=n;
        }
        if(begin<end) { SetFlag<HardEvent::MTE3_S>(finalStore); WaitFlag<HardEvent::MTE3_S>(finalStore); }
        return true;
    }
    __aicore__ inline void WidePeriodicIndex(LocalTensor<uint32_t> idx,
            uint32_t aligned,int32_t lo,int32_t valid,bool reverse) {
        // Every Gather lane is either within one freshly loaded span or zero.
        // All vector operands start on a 32-byte UB boundary, including tails.
        auto ramp=rowOutput_.Get<float>(); auto work=rowTmp_.Get<float>();
        auto mask=rowCast_.Get<uint8_t>();
        const float center=static_cast<float>(lo)+0.5f*static_cast<float>(valid-1);
        const float radius=0.5f*static_cast<float>(valid-1);
        Duplicate(idx,static_cast<uint32_t>(0),aligned); PipeBarrier<PIPE_V>();
        CreateVecIndex(ramp,-center,aligned); PipeBarrier<PIPE_V>();
        Abs(work,ramp,aligned); PipeBarrier<PIPE_V>();
        Compares(mask,work,radius,CMPMODE::LE,aligned); PipeBarrier<PIPE_V>();
        Muls(ramp,ramp,reverse?-4.0f:4.0f,aligned); PipeBarrier<PIPE_V>();
        const float origin=reverse?8.0f+static_cast<float>(lo+valid-1)-center:
                                   8.0f+center-static_cast<float>(lo);
        Adds(ramp,ramp,4.0f*origin,aligned); PipeBarrier<PIPE_V>();
        Select(work,mask,ramp,idx.ReinterpretCast<float>(),SELMODE::VSEL_TENSOR_TENSOR_MODE,aligned);
        PipeBarrier<PIPE_V>();
        Cast(idx.ReinterpretCast<int32_t>(),work,RoundMode::CAST_RINT,aligned);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline bool WidePeriodic() {
        if constexpr(Mode!=2 && Mode!=3) return false;
        const uint32_t last=RankValue()-1;
        const int64_t width=td_->inputShape[last],outWidth=td_->outputShape[last];
        if((width<=4096 && outWidth<=4096) || outWidth<32 || width<=0) return false;
        const int64_t period=Mode==3?outWidth:2*outWidth;
        if(width/period+(width%period!=0)>64) return false;
        const int64_t begin=static_cast<int64_t>(GetBlockIdx())*td_->blockFactor;
        if(begin>=td_->totalNum) return true;
        int64_t end=begin+td_->blockFactor;
        if(end>td_->totalNum) end=td_->totalNum;
        // The original 256-element output ownership is preserved. Row splits
        // are within the owning block; adjacent cores never share a DMA block.
        pipe_.InitBuffer(rowRaw_,1024*sizeof(T));
        pipe_.InitBuffer(rowSource_,1040*4);
        pipe_.InitBuffer(rowSum_,1024*4);
        pipe_.InitBuffer(rowTmp_,1024*4);
        pipe_.InitBuffer(rowOutput_,1024*4);
        pipe_.InitBuffer(rowCast_,1024*sizeof(T));
        pipe_.InitBuffer(rowIndex_,1024*4);
        auto raw=rowRaw_.Get<T>(); auto source=rowSource_.Get<float>();
        auto sum=rowSum_.Get<float>(); auto temp=rowTmp_.Get<float>();
        auto casted=rowCast_.Get<T>(); auto idx=rowIndex_.Get<uint32_t>();
        int64_t shift=front_[last]%period; if(shift<0) shift+=period;
        for(int64_t base=begin;base<end;) {
            if(base!=begin) { SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0); }
            const int64_t row=base/outWidth,q0=base%outWidth;
            int64_t count=end-base;
            if(count>outWidth-q0) count=outWidth-q0;
            if(count>1024) count=1024;
            const uint32_t n=static_cast<uint32_t>(count),aligned=(n+63)/64*64;
            Duplicate(sum,0.0f,aligned); Duplicate(source,0.0f,8); PipeBarrier<PIPE_V>();
            InverseAxis axes[8]; int64_t cursor[8]={0},flat=row; bool empty=false;
            for(int32_t d=static_cast<int32_t>(last)-1;d>=0;--d) {
                const int64_t q=flat%td_->outputShape[d]; flat/=td_->outputShape[d];
                axes[d]=Axis(d,q); empty=empty || axes[d].Size()==0;
            }
            bool done=empty;
            while(!done) {
                int64_t offset=0;
                for(uint32_t d=0;d<last;++d) offset+=axes[d].At(cursor[d])*td_->inputStride[d];
                for(uint32_t family=0;family<(Mode==2?2:1);++family) {
                    const bool reverse=family==1;
                    for(uint32_t pos=0;pos<n;) {
                        const int64_t t=reverse?(shift+period-1-q0-pos)%period:(shift+q0+pos)%period;
                        int64_t span=n-pos,limit=reverse?t+1:period-t;
                        if(span>limit) span=limit;
                        for(int64_t cycle=0;cycle<width;cycle+=period) {
                            const int64_t first=t+cycle;
                            int64_t skip=0,valid=span,start=first;
                            if(reverse) {
                                if(first-span+1>=width) break;
                                if(first>=width) skip=first-width+1;
                                valid=span-skip;
                                if(valid<=0) continue;
                                start=first-skip-valid+1;
                            } else {
                                if(first>=width) break;
                                if(valid>width-first) valid=width-first;
                            }
                            WidePeriodicIndex(idx,aligned,pos+static_cast<uint32_t>(skip),
                                              static_cast<uint32_t>(valid),reverse);
                            // Previous Gather has consumed source/raw before reuse.
                            SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                            DataCopyExtParams cp{1,static_cast<uint32_t>(valid*sizeof(T)),0,0,0};
                            DataCopyPadExtParams<T> pp{false,0,0,0};
                            if constexpr(std::is_same<T,float>::value) DataCopyPad(source[8],x_[offset+start],cp,pp);
                            else DataCopyPad(raw,x_[offset+start],cp,pp);
                            SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
                            if constexpr(!std::is_same<T,float>::value) {
                                Cast(source[8],raw,RoundMode::CAST_NONE,static_cast<uint32_t>(valid));
                                PipeBarrier<PIPE_V>();
                            }
                            Gather(temp,source,idx,0,aligned); PipeBarrier<PIPE_V>();
                            Add(sum,sum,temp,aligned); PipeBarrier<PIPE_V>();
                        }
                        pos+=static_cast<uint32_t>(span);
                    }
                }
                if(last==0) done=true;
                for(int32_t d=static_cast<int32_t>(last)-1;d>=0;--d) {
                    if(++cursor[d]<axes[d].Size()) break;
                    cursor[d]=0; if(d==0) done=true;
                }
            }
            DataCopyExtParams cp{1,static_cast<uint32_t>(n*sizeof(T)),0,0,0};
            if constexpr(std::is_same<T,float>::value) {
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                DataCopyPad(y_[base],sum,cp);
            } else {
                Cast(casted,sum,RoundMode::CAST_RINT,n);
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                DataCopyPad(y_[base],casted,cp);
            }
            base+=n;
        }
        SetFlag<HardEvent::MTE3_S>(0); WaitFlag<HardEvent::MTE3_S>(0);
        return true;
    }

    __aicore__ inline bool WideRows() {
        const uint32_t last=RankValue()-1;
        const int64_t width=td_->inputShape[last],outWidth=td_->outputShape[last];
        const int64_t front=front_[last],back=width-outWidth-front;
        const bool extendedEdge=Mode==1 && (front>32 || back>32);
        if((width<=4096 && outWidth<=4096) || outWidth<=1 ||
            (Mode!=0 && Mode!=1) || front<0 || back<0 || (Mode==1 && (front>65536 || back>65536)) ||
            (Mode==0 && (front>=outWidth || back>=outWidth))) return false;
        // Reuse the existing UB budget. Each task owns one output row tile;
        // Center and up to 1024 elements from each edge fit independently.
        pipe_.InitBuffer(rowRaw_,4096*sizeof(T));
        pipe_.InitBuffer(rowSource_,4096*4);
        pipe_.InitBuffer(rowSum_,4104*4);
        pipe_.InitBuffer(rowTmp_,4096*4);
        pipe_.InitBuffer(rowOutput_,4096*4);
        pipe_.InitBuffer(rowCast_,4096*sizeof(T));
        pipe_.InitBuffer(rowIndex_,3*4096*4);
        auto raw=rowRaw_.Get<T>(); auto source=rowSource_.Get<float>();
        auto sum=rowSum_.Get<float>(); auto temp=rowTmp_.Get<float>();
        auto casted=rowCast_.Get<T>(); auto idx=rowIndex_.Get<uint32_t>();
        const int64_t tiles=outWidth/1024+(outWidth%1024!=0),rows=td_->totalNum/outWidth;
        const int64_t tasks=rows*tiles;
        int64_t perCore=tasks/GetBlockNum()+(tasks%GetBlockNum()!=0);
        if(extendedEdge) {
            // New long-edge tasks own complete groups of aligned rows.
            int64_t a=32/sizeof(T),b=outWidth;
            while(b) { const int64_t rem=a%b; a=b; b=rem; }
            const int64_t rowAlign=(32/sizeof(T))/a;
            const int64_t taskAlign=rowAlign==1?1:rowAlign*tiles;
            perCore=(perCore/taskAlign+(perCore%taskAlign!=0))*taskAlign;
        }
        const int64_t begin=static_cast<int64_t>(GetBlockIdx())*perCore;
        if(begin>=tasks) return true;
        const int64_t end=tasks-begin<perCore?tasks:begin+perCore;
        for(int64_t task=begin;task<end;++task) {
            if(task!=begin) { SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0); }
            const int64_t row=task/tiles,start=(task%tiles)*1024;
            const uint32_t n=static_cast<uint32_t>(outWidth-start<1024?outWidth-start:1024);
            const uint32_t aligned=(n+7)/8*8;
            int64_t lb=0,le=0,rb=0,re=0,ls=0,rs=0;
            if(Mode==0) {
                lb=start>1?start:1; le=start+n<front+1?start+n:front+1;
                if(le<lb) le=lb;
                rb=start>outWidth-1-back?start:outWidth-1-back;
                re=start+n<outWidth-1?start+n:outWidth-1;
                if(re<rb) re=rb;
                ls=front-le+1; rs=front+2*(outWidth-1)-re+1;
            } else {
                le=start==0?front:0; re=start+n==outWidth?back:0;
                ls=0; rs=front+outWidth;
            }
            const uint32_t ln=static_cast<uint32_t>(le-lb),rn=static_cast<uint32_t>(re-rb);
            if(Mode==0 && (ln || rn)) {
                if(ln>=128 || rn>=128) {
                Duplicate(idx,static_cast<uint32_t>(0),2048); PipeBarrier<PIPE_V>();
                const uint32_t indexCount=(n+63)/64*64;
                if(ln>=128) ReflectionPlane(idx,indexCount,lb-start,le-1-start,1032+le-1-start);
                if(rn>=128) ReflectionPlane(idx[1024],indexCount,rb-start,re-1-start,2056+re-1-start);
                if((ln && ln<128) || (rn && rn<128)) {
                    SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
                    if(ln<128) for(int64_t q=lb;q<le;++q) idx.SetValue(q-start,static_cast<uint32_t>((1032+le-1-q)*4));
                    if(rn<128) for(int64_t q=rb;q<re;++q) idx.SetValue(1024+q-start,static_cast<uint32_t>((2056+re-1-q)*4));
                    SetFlag<HardEvent::S_V>(0); WaitFlag<HardEvent::S_V>(0);
                }
                } else {
                Duplicate(idx,static_cast<uint32_t>(0),2048);
                SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
                for(int64_t q=lb;q<le;++q) idx.SetValue(q-start,static_cast<uint32_t>((1032+le-1-q)*4));
                for(int64_t q=rb;q<re;++q) idx.SetValue(1024+q-start,static_cast<uint32_t>((2056+re-1-q)*4));
                SetFlag<HardEvent::S_V>(0); WaitFlag<HardEvent::S_V>(0);
                }
            }
            Duplicate(sum,0.0f,3080); PipeBarrier<PIPE_V>();
            InverseAxis axes[8]; int64_t cursor[8]={0},flat=row; bool empty=false;
            for(int32_t d=static_cast<int32_t>(last)-1;d>=0;--d) {
                const int64_t q=flat%td_->outputShape[d]; flat/=td_->outputShape[d];
                axes[d]=Axis(d,q); empty=empty || axes[d].Size()==0;
            }
            bool done=empty;
            while(!done) {
                int64_t offset=0;
                for(uint32_t d=0;d<last;++d) offset+=axes[d].At(cursor[d])*td_->inputStride[d];
                SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                DataCopyExtParams cp{1,static_cast<uint32_t>(n*sizeof(T)),0,0,0};
                DataCopyPadExtParams<T> pp{false,0,0,0};
                DataCopyPad(raw,x_[offset+front+start],cp,pp);
                if(ln && ln<=1024) { cp.blockLen=ln*sizeof(T); DataCopyPad(raw[1024],x_[offset+ls],cp,pp); }
                if(rn && rn<=1024) { cp.blockLen=rn*sizeof(T); DataCopyPad(raw[2048],x_[offset+rs],cp,pp); }
                SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
                if constexpr(std::is_same<T,float>::value) {
                    Add(sum[8],sum[8],raw,n);
                    if(ln && ln<=1024) Add(sum[1032],sum[1032],raw[1024],ln);
                    if(rn && rn<=1024) Add(sum[2056],sum[2056],raw[2048],rn);
                } else {
                    Cast(source,raw,RoundMode::CAST_NONE,n);
                    if(ln && ln<=1024) Cast(source[1024],raw[1024],RoundMode::CAST_NONE,ln);
                    if(rn && rn<=1024) Cast(source[2048],raw[2048],RoundMode::CAST_NONE,rn);
                    PipeBarrier<PIPE_V>();
                    Add(sum[8],sum[8],source,n);
                    if(ln && ln<=1024) Add(sum[1032],sum[1032],source[1024],ln);
                    if(rn && rn<=1024) Add(sum[2056],sum[2056],source[2048],rn);
                }
                PipeBarrier<PIPE_V>();
                if constexpr(Mode==1) {
                    for(uint32_t side=0;side<2;++side) {
                        const uint32_t length=side==0?ln:rn;
                        const int64_t first=side==0?ls:rs;
                        const uint32_t dst=side==0?1032:2056;
                        if(length<=1024) continue;
                        for(uint32_t pos=0;pos<length;pos+=1024) {
                            const uint32_t chunk=length-pos<1024?length-pos:1024;
                            SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                            cp.blockLen=chunk*sizeof(T);
                            DataCopyPad(raw[1024],x_[offset+first+pos],cp,pp);
                            SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
                            if constexpr(std::is_same<T,float>::value) Add(sum[dst],sum[dst],raw[1024],chunk);
                            else {
                                Cast(source[1024],raw[1024],RoundMode::CAST_NONE,chunk);
                                PipeBarrier<PIPE_V>(); Add(sum[dst],sum[dst],source[1024],chunk);
                            }
                            PipeBarrier<PIPE_V>();
                        }
                    }
                }
                if(last==0) done=true;
                for(int32_t d=static_cast<int32_t>(last)-1;d>=0;--d) {
                    if(++cursor[d]<axes[d].Size()) break;
                    cursor[d]=0; if(d==0) done=true;
                }
            }
            if(Mode==0) {
                if(ln) { Gather(temp,sum,idx,0,aligned); PipeBarrier<PIPE_V>();
                    Add(sum[8],sum[8],temp,aligned); PipeBarrier<PIPE_V>(); }
                if(rn) { Gather(temp,sum,idx[1024],0,aligned); PipeBarrier<PIPE_V>();
                    Add(sum[8],sum[8],temp,aligned); PipeBarrier<PIPE_V>(); }
            } else if(ln || rn) {
                SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
                if(ln) {
                    float v=sum.GetValue(8);
                    if(ln>=64) {
                        ReduceSum(temp,sum[1032],temp[8],static_cast<int32_t>(ln<1024?ln:1024));
                        v+=temp.GetValue(0);
                        SetFlag<HardEvent::S_V>(0); WaitFlag<HardEvent::S_V>(0);
                    } else for(uint32_t j=0;j<ln;++j) v+=sum.GetValue(1032+j);
                    sum.SetValue(8,v);
                }
                if(rn) {
                    float v=sum.GetValue(8+n-1);
                    if(rn>=64) {
                        ReduceSum(temp,sum[2056],temp[8],static_cast<int32_t>(rn<1024?rn:1024));
                        v+=temp.GetValue(0);
                    } else for(uint32_t j=0;j<rn;++j) v+=sum.GetValue(2056+j);
                    sum.SetValue(8+n-1,v);
                }
                SetFlag<HardEvent::S_V>(0); WaitFlag<HardEvent::S_V>(0);
            }
            DataCopyExtParams cp{1,static_cast<uint32_t>(n*sizeof(T)),0,0,0};
            if constexpr(std::is_same<T,float>::value) {
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                DataCopyPad(y_[row*outWidth+start],sum[8],cp);
            } else {
                Cast(casted,sum[8],RoundMode::CAST_RINT,n);
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                DataCopyPad(y_[row*outWidth+start],casted,cp);
            }
        }
        return true;
    }
    __aicore__ inline void CopyIdentity() {
        pipe_.InitBuffer(copyBuf_,8192*sizeof(T));
        auto local=copyBuf_.Get<T>();
        const int64_t begin=static_cast<int64_t>(GetBlockIdx())*td_->blockFactor;
        int64_t end=begin+td_->blockFactor; if(end>td_->totalNum) end=td_->totalNum;
        for(int64_t base=begin;base<end;base+=8192) {
            if(base!=begin) {
                SetFlag<HardEvent::MTE3_S>(0); WaitFlag<HardEvent::MTE3_S>(0);
                SetFlag<HardEvent::S_MTE2>(0); WaitFlag<HardEvent::S_MTE2>(0);
            }
            const uint32_t n=static_cast<uint32_t>(end-base<8192?end-base:8192);
            DataCopyExtParams cp{1,static_cast<uint32_t>(n*sizeof(T)),0,0,0};
            DataCopyPadExtParams<T> pp{false,0,0,0};
            DataCopyPad(local,x_[base],cp,pp);
            SetFlag<HardEvent::MTE2_MTE3>(0); WaitFlag<HardEvent::MTE2_MTE3>(0);
            DataCopyPad(y_[base],local,cp);
        }
    }
    __aicore__ inline void ReflectionPlane(LocalTensor<uint32_t> dst,
            uint32_t count,int64_t lo,int64_t hi,int64_t sourceBase) {
        auto ramp=rowSource_.Get<float>();
        auto work=rowSum_.Get<float>();
        auto mask=rowTmp_.Get<uint8_t>();
        auto zero=rowOutput_.Get<float>();
        const float center=0.5f*static_cast<float>(lo+hi);
        const float radius=0.5f*static_cast<float>(hi-lo);
        PipeBarrier<PIPE_V>();
        CreateVecIndex(ramp,-center,count); PipeBarrier<PIPE_V>();
        Abs(work,ramp,count); PipeBarrier<PIPE_V>();
        Compares(mask,work,radius,CMPMODE::LE,count); PipeBarrier<PIPE_V>();
        Muls(ramp,ramp,-4.0f,count); PipeBarrier<PIPE_V>();
        Adds(ramp,ramp,4.0f*(static_cast<float>(sourceBase)-center),count); PipeBarrier<PIPE_V>();
        Duplicate(zero,0.0f,count); PipeBarrier<PIPE_V>();
        Select(work,mask,ramp,zero,SELMODE::VSEL_TENSOR_TENSOR_MODE,count); PipeBarrier<PIPE_V>();
        Cast(dst.ReinterpretCast<int32_t>(),work,RoundMode::CAST_RINT,count); PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void PeriodicPlanes(LocalTensor<uint32_t> idx,
            uint32_t count,uint32_t width,uint32_t folds) {
        // Vector lanes are rounded independently from the logical period.
        const uint32_t logicalWidth=td_->outputShape[RankValue()-1];
        const uint32_t period=Mode==3?logicalWidth:2*logicalWidth;
        int64_t shift=front_[RankValue()-1]%period; if(shift<0) shift+=period;
        auto first=rowOutput_.Get<float>(); auto second=rowSource_.Get<float>();
        auto work=rowSum_.Get<float>(); auto temp=rowTmp_.Get<float>();
        auto mask=rowCast_.Get<uint8_t>(); auto validMask=mask[512];
        CreateVecIndex(work,static_cast<float>(shift),count); PipeBarrier<PIPE_V>();
        Adds(temp,work,-static_cast<float>(static_cast<int32_t>(period)),count); PipeBarrier<PIPE_V>();
        Compares(mask,work,static_cast<float>(static_cast<int32_t>(period)),CMPMODE::LT,count); PipeBarrier<PIPE_V>();
        Select(first,mask,work,temp,SELMODE::VSEL_TENSOR_TENSOR_MODE,count); PipeBarrier<PIPE_V>();
        const uint32_t quotient=width/period,remainder=width%period;
        if(Mode==2) {
            CreateVecIndex(work,0.0f,count); PipeBarrier<PIPE_V>();
            Muls(temp,work,-1.0f,count); PipeBarrier<PIPE_V>();
            Adds(work,temp,static_cast<float>(shift+period-1),count); PipeBarrier<PIPE_V>();
            Adds(temp,work,-static_cast<float>(static_cast<int32_t>(period)),count); PipeBarrier<PIPE_V>();
            Compares(mask,work,static_cast<float>(static_cast<int32_t>(period)),CMPMODE::LT,count); PipeBarrier<PIPE_V>();
            Select(second,mask,work,temp,SELMODE::VSEL_TENSOR_TENSOR_MODE,count); PipeBarrier<PIPE_V>();
            // Axis first progression has quotient + (first < remainder) terms.
            Compares(mask,first,static_cast<float>(static_cast<int32_t>(remainder)),CMPMODE::LT,count); PipeBarrier<PIPE_V>();
        }
        for(uint32_t k=0;k<folds;++k) {
            auto plane=idx[k*count].template ReinterpretCast<float>();
            if(Mode==3 || k<quotient) {
                Adds(plane,first,static_cast<float>(static_cast<int32_t>(k*period)),count); PipeBarrier<PIPE_V>();
            } else if(k==quotient) {
                Adds(work,first,static_cast<float>(static_cast<int32_t>(k*period)),count); PipeBarrier<PIPE_V>();
                Select(plane,mask,work,second,SELMODE::VSEL_TENSOR_TENSOR_MODE,count); PipeBarrier<PIPE_V>();
            } else {
                Adds(work,second,static_cast<float>(static_cast<int32_t>((k-quotient)*period)),count); PipeBarrier<PIPE_V>();
                Adds(temp,work,-static_cast<float>(static_cast<int32_t>(period)),count); PipeBarrier<PIPE_V>();
                Select(plane,mask,temp,work,SELMODE::VSEL_TENSOR_TENSOR_MODE,count); PipeBarrier<PIPE_V>();
            }
            Compares(validMask,plane,static_cast<float>(static_cast<int32_t>(width)),CMPMODE::LT,count); PipeBarrier<PIPE_V>();
            Muls(temp,plane,4.0f,count); PipeBarrier<PIPE_V>();
            Adds(work,temp,32.0f,count); PipeBarrier<PIPE_V>();
            Select(temp,validMask,work,0.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,count); PipeBarrier<PIPE_V>();
            Cast(idx[k*count].template ReinterpretCast<int32_t>(),temp,RoundMode::CAST_RINT,count); PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline bool RowVectors() {
        const uint32_t last=RankValue()-1;
        const uint32_t width=static_cast<uint32_t>(td_->inputShape[last]);
        const uint32_t outWidth=static_cast<uint32_t>(td_->outputShape[last]);
        const bool direct=front_[last]==0 && width==outWidth;
        // All source columns map to the only output column in these modes.
        const bool collapseLast=outWidth==1 && width>1 && Mode!=4;
        const uint32_t periodicAligned=(outWidth+63)/64*64;
        const uint32_t period=Mode==3?outWidth:2*outWidth;
        const uint32_t periodicFolds=(width/period+(width%period!=0))*(Mode==2?2:1);
        const bool vectorPeriodic=!direct && !collapseLast && (Mode==2 || Mode==3) &&
            outWidth>=32 && periodicFolds*periodicAligned<=3*4096;
        const uint32_t aligned=vectorPeriodic?periodicAligned:(outWidth+7)/8*8;
        const int64_t front=front_[last],back=static_cast<int64_t>(width)-outWidth-front;
        const bool fast=td_->algorithm>=2 && Mode==0 && outWidth>1 &&
            front>=0 && back>=0 && front<outWidth && back<outWidth;
        const bool edge=td_->algorithm>=3 && Mode==1 && outWidth>1 && front>=0 && back>=0;
        uint32_t folds=1;
        if(vectorPeriodic) {
            const uint32_t period=Mode==3?outWidth:2*outWidth;
            folds=(width/period+(width%period!=0))*(Mode==2?2:1);
        } else if(fast) folds=1+(front>0)+(back>0);
        else if (!direct && !edge && !collapseLast) {
            // This is a resource gate, not a semantic limit: more contributions
            // use the unbounded generic inverse enumerator.
            const int64_t maxFolds=td_->totalNum<8?3:static_cast<int64_t>(3*4096/aligned);
            for(uint32_t j=0;j<outWidth;++j) {
                const auto a=Axis(last,j);
                if(a.Size()>maxFolds) return false;
                if(a.Size()>folds) folds=static_cast<uint32_t>(a.Size());
            }
        }
        pipe_.InitBuffer(rowRaw_,4096*sizeof(T));
        pipe_.InitBuffer(rowSource_,4096*4);
        pipe_.InitBuffer(rowSum_,4104*4);
        pipe_.InitBuffer(rowTmp_,4096*4);
        pipe_.InitBuffer(rowOutput_,4096*4);
        pipe_.InitBuffer(rowCast_,4096*sizeof(T));
        pipe_.InitBuffer(rowIndex_,3*4096*4);
        auto idx=rowIndex_.Get<uint32_t>();
        if(!direct && (fast || edge)) {
            auto ramp=rowSource_.Get<float>();
            auto signedIdx=idx.ReinterpretCast<int32_t>();
            CreateVecIndex(ramp,static_cast<float>(front+8),aligned);
            PipeBarrier<PIPE_V>(); Muls(ramp,ramp,4.0f,aligned); PipeBarrier<PIPE_V>();
            Cast(signedIdx,ramp,RoundMode::CAST_RINT,aligned);
            if(folds>1) Duplicate(idx[aligned],static_cast<uint32_t>(0),(folds-1)*aligned);
            // Count comparisons require complete 256B repeats. Rounded extra
            // lanes are zero and stay inside the existing 3*4096 index buffer.
            const uint32_t indexCount=(aligned+63)/64*64;
            if(fast && front>=64) ReflectionPlane(idx[aligned],indexCount,1,front,front+8);
            const uint32_t backPlane=1+(fast && front>0);
            if(fast && back>=64) ReflectionPlane(idx[backPlane*aligned],indexCount,
                outWidth-1-back,outWidth-2,front+2*(outWidth-1)+8);
            SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
            for(uint32_t j=outWidth;j<aligned;++j) idx.SetValue(j,0);
            uint32_t k=1;
            if(fast && front>0) {
                if(front<64) for(int64_t j=1;j<=front;++j)
                    idx.SetValue(k*aligned+j,static_cast<uint32_t>((front-j+8)*4));
                ++k;
            }
            if(fast && back>0 && back<64) {
                for(int64_t j=outWidth-1-back;j<outWidth-1;++j)
                    idx.SetValue(k*aligned+j,static_cast<uint32_t>((front+2*(outWidth-1)-j+8)*4));
            }
            SetFlag<HardEvent::S_V>(0); WaitFlag<HardEvent::S_V>(0);
        } else if(vectorPeriodic) {
            PeriodicPlanes(idx,aligned,width,folds);
        } else if(!direct && !collapseLast) {
            for(uint32_t j=0;j<aligned;++j) {
                InverseAxis a{{0,0},{0,0},1};
                if(j<outWidth) a=Axis(last,j);
                for(uint32_t k=0;k<folds;++k)
                    idx.SetValue(k*aligned+j,k<a.Size()?static_cast<uint32_t>((a.At(k)+8)*4):0);
            }
            SetFlag<HardEvent::S_V>(0); WaitFlag<HardEvent::S_V>(0);
        }
        auto sum=rowSum_.Get<float>();
        auto raw=rowRaw_.Get<T>();
        auto converted=rowSource_.Get<float>();
        auto temp=rowTmp_.Get<float>();
        auto result=rowOutput_.Get<float>();
        auto casted=rowCast_.Get<T>();
        const int64_t rows=td_->totalNum/outWidth;
        int64_t rowBlock=(rows+GetBlockNum()-1)/GetBlockNum();
        if(td_->algorithm==6 || collapseLast) {
            int64_t a=32/sizeof(T),b=outWidth;
            while(b) { const int64_t rem=a%b; a=b; b=rem; }
            const int64_t rowAlign=(32/sizeof(T))/a;
            rowBlock=(rowBlock/rowAlign+(rowBlock%rowAlign!=0))*rowAlign;
        }
        const int64_t begin=static_cast<int64_t>(GetBlockIdx())*rowBlock;
        int64_t end=begin+rowBlock; if(end>rows) end=rows;
        const bool cacheRows=td_->algorithm>=5 && td_->inputNum<=4096 && width%8==0;
        if(cacheRows) {
            if(begin>=end) return true;
            DataCopyExtParams cp{1,static_cast<uint32_t>(td_->inputNum*sizeof(T)),0,0,0};
            DataCopyPadExtParams<T> pp{false,0,0,0};
            DataCopyPad(raw,x_,cp,pp);
            SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
            if constexpr(!std::is_same<T,float>::value) {
                Cast(converted,raw,RoundMode::CAST_NONE,static_cast<uint32_t>(td_->inputNum));
                PipeBarrier<PIPE_V>();
            }
        }
        for(int64_t row=begin;row<end;++row) {
            if(row!=begin) { SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0); }
            Duplicate(sum,0.0f,((width+7)/8)*8+8);
            PipeBarrier<PIPE_V>();
            InverseAxis axes[8]; int64_t cursor[8]={0},flat=row; bool empty=false;
            for(int32_t d=static_cast<int32_t>(last)-1;d>=0;--d) {
                const int64_t q=flat%td_->outputShape[d]; flat/=td_->outputShape[d];
                axes[d]=Axis(d,q); empty=empty||axes[d].Size()==0;
            }
            bool done=empty;
            while(!done) {
                int64_t offset=0;
                for(uint32_t d=0;d<last;++d) offset+=axes[d].At(cursor[d])*td_->inputStride[d];
                if(cacheRows) {
                    if constexpr(std::is_same<T,float>::value) Add(sum[8],sum[8],raw[offset],width);
                    else Add(sum[8],sum[8],converted[offset],width);
                } else {
                    SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                    DataCopyExtParams cp{1,static_cast<uint32_t>(width*sizeof(T)),0,0,0};
                    DataCopyPadExtParams<T> pp{false,0,0,0};
                    DataCopyPad(raw,x_[offset],cp,pp);
                    SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
                    if constexpr(std::is_same<T,float>::value) Add(sum[8],sum[8],raw,width);
                    else {
                        Cast(converted,raw,RoundMode::CAST_NONE,width);
                        PipeBarrier<PIPE_V>(); Add(sum[8],sum[8],converted,width);
                    }
                }
                PipeBarrier<PIPE_V>();
                if(last==0) done=true;
                for(int32_t d=static_cast<int32_t>(last)-1;d>=0;--d) {
                    if(++cursor[d]<axes[d].Size()) break;
                    cursor[d]=0; if(d==0) done=true;
                }
            }
            LocalTensor<float> ready=sum[8];
            if(collapseLast) {
                ReduceSum(result,sum[8],temp,static_cast<int32_t>(width));
                ready=result;
            } else if(!direct) {
                if constexpr(SpecKey==5 || Mode==2 || Mode==3) {
                    Gather(result,sum,idx,0,aligned); PipeBarrier<PIPE_V>();
                    for(uint32_t k=1;k<folds;++k) {
                        Gather(temp,sum,idx[k*aligned],0,aligned);
                        PipeBarrier<PIPE_V>(); Add(result,result,temp,aligned); PipeBarrier<PIPE_V>();
                    }
                } else {
                Duplicate(result,0.0f,aligned); PipeBarrier<PIPE_V>();
                for(uint32_t k=0;k<folds;++k) {
                    Gather(temp,sum,idx[k*aligned],0,aligned);
                    PipeBarrier<PIPE_V>(); Add(result,result,temp,aligned); PipeBarrier<PIPE_V>();
                }
                }
                if(edge && (front || back)) {
                    SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
                    float left=result.GetValue(0),right=result.GetValue(outWidth-1);
                    // Long edge ranges use the arch22 count reduction. Keep
                    // short boundaries scalar to avoid extra reduction setup.
                    if(front>=64) {
                        ReduceSum(temp,sum[8],temp[8],static_cast<int32_t>(front));
                        left+=temp.GetValue(0);
                        // Complete the scalar read before temp is reused.
                        SetFlag<HardEvent::S_V>(0); WaitFlag<HardEvent::S_V>(0);
                    } else for(int64_t j=0;j<front;++j) left+=sum.GetValue(8+j);
                    const int64_t rightBegin=front+outWidth;
                    if(back>=64) {
                        const int64_t vectorBegin=(rightBegin+7)/8*8;
                        for(int64_t j=rightBegin;j<vectorBegin;++j) right+=sum.GetValue(8+j);
                        ReduceSum(temp,sum[8+vectorBegin],temp[8],
                                  static_cast<int32_t>(width-vectorBegin));
                        right+=temp.GetValue(0);
                    } else for(int64_t j=rightBegin;j<width;++j) right+=sum.GetValue(8+j);
                    result.SetValue(0,left); result.SetValue(outWidth-1,right);
                    SetFlag<HardEvent::S_V>(0); WaitFlag<HardEvent::S_V>(0);
                }
                ready=result;
            }
            DataCopyExtParams cp{1,static_cast<uint32_t>(outWidth*sizeof(T)),0,0,0};
            if constexpr(std::is_same<T,float>::value) {
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                DataCopyPad(y_[row*outWidth],ready,cp);
            } else {
                Cast(casted,ready,RoundMode::CAST_RINT,outWidth);
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                DataCopyPad(y_[row*outWidth],casted,cp);
            }
        }
        return true;
    }
    __aicore__ inline InverseAxis Axis(uint32_t d,int64_t q) const {
        InverseAxis a{{0,0},{0,0},1};
        const int64_t n=td_->outputShape[d],l=td_->inputShape[d],p=front_[d];
        if (Mode==4) {
            a.first[0]=p+q; a.count[0]=p+q>=0 && p+q<l?1:0; return a;
        }
        if (n==1) { a.count[0]=l; return a; }
        if (Mode==1) {
            if (q==0) {
                int64_t end=p+1; if (end>l) end=l; a.count[0]=end>0?end:0;
            } else if (q==n-1) {
                int64_t begin=p+n-1; if (begin<0) begin=0;
                a.first[0]=begin; a.count[0]=l>begin?l-begin:0;
            } else {
                a.first[0]=p+q; a.count[0]=p+q>=0 && p+q<l?1:0;
            }
            return a;
        }
        a.step=Mode==3?n:(Mode==2?2*n:2*(n-1));
        a.first[0]=(p+q)%a.step;
        if (a.first[0]<0) a.first[0]+=a.step;
        if (a.first[0]<l) a.count[0]=(l-1-a.first[0])/a.step+1;
        if (Mode!=3 && (Mode==2 || (q!=0 && q!=n-1))) {
            a.first[1]=(Mode==2?p+2*n-1-q:p-q)%a.step;
            if (a.first[1]<0) a.first[1]+=a.step;
            if (a.first[1]<l) a.count[1]=(l-1-a.first[1])/a.step+1;
        }
        return a;
    }
    __aicore__ inline float Read(int64_t offset) {
        if (offset<cacheBegin_ || offset>=cacheEnd_) {
            if (cacheBegin_>=0) { SetFlag<HardEvent::S_MTE2>(0); WaitFlag<HardEvent::S_MTE2>(0); }
            cacheBegin_=offset/1024*1024; cacheEnd_=cacheBegin_+1024;
            if (cacheEnd_>td_->inputNum) cacheEnd_=td_->inputNum;
            DataCopyExtParams cp{1,static_cast<uint32_t>((cacheEnd_-cacheBegin_)*sizeof(T)),0,0,0};
            DataCopyPadExtParams<T> pp{false,0,0,0};
            DataCopyPad(cacheBuf_.Get<T>(),x_[cacheBegin_],cp,pp);
            SetFlag<HardEvent::MTE2_S>(0); WaitFlag<HardEvent::MTE2_S>(0);
        }
        if constexpr (std::is_same<T,bfloat16_t>::value) {
            union Bits { uint32_t u; float f; } bits;
            bits.u=static_cast<uint32_t>(cacheBuf_.Get<uint16_t>().GetValue(offset-cacheBegin_))<<16;
            return bits.f;
        } else return static_cast<float>(cacheBuf_.Get<T>().GetValue(offset-cacheBegin_));
    }
    __aicore__ inline void Generic() {
        const int64_t begin=static_cast<int64_t>(GetBlockIdx())*td_->blockFactor;
        int64_t end=begin+td_->blockFactor; if (end>td_->totalNum) end=td_->totalNum;
        auto out=outBuf_.Get<T>();
        for (int64_t base=begin;base<end;base+=256) {
            if (base!=begin) { SetFlag<HardEvent::MTE3_S>(0); WaitFlag<HardEvent::MTE3_S>(0); }
            const uint32_t count=static_cast<uint32_t>(end-base<256?end-base:256);
            for (uint32_t v=0;v<count;++v) {
                InverseAxis axes[8]; int64_t cursor[8]={0},flat=base+v; bool empty=false;
                for (int32_t d=RankValue()-1;d>=0;--d) {
                    const int64_t q=flat%td_->outputShape[d]; flat/=td_->outputShape[d];
                    axes[d]=Axis(d,q); empty=empty||axes[d].Size()==0;
                }
                float acc=0.0f; bool done=empty;
                while (!done) {
                    int64_t offset=0;
                    for (uint32_t d=0;d<RankValue();++d) offset+=axes[d].At(cursor[d])*td_->inputStride[d];
                    acc+=Read(offset);
                    for (int32_t d=RankValue()-1;d>=0;--d) {
                        if (++cursor[d]<axes[d].Size()) break;
                        cursor[d]=0; if (d==0) done=true;
                    }
                }
                if constexpr (std::is_same<T,bfloat16_t>::value) {
                    union Bits { uint32_t u; float f; } bits;
                    bits.f=acc;
                    if ((bits.u&0x7fffffffU)>0x7f800000U)
                        outBuf_.Get<uint16_t>().SetValue(v,static_cast<uint16_t>((bits.u>>16)|0x40U));
                    else outBuf_.Get<uint16_t>().SetValue(v,static_cast<uint16_t>((bits.u+0x7fffU+((bits.u>>16)&1U))>>16));
                } else out.SetValue(v,static_cast<T>(acc));
            }
            SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);
            DataCopyExtParams cp{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
            DataCopyPad(y_[base],out,cp);
        }
    }
    TPipe pipe_;
    TBuf<TPosition::VECCALC> padsBuf_,cacheBuf_,outBuf_;
    TBuf<TPosition::VECCALC> rowRaw_,rowSource_,rowSum_,rowTmp_,rowOutput_,rowCast_,rowIndex_;
    TBuf<TPosition::VECCALC> copyBuf_;
    GlobalTensor<T> x_,y_;
    const PadV3GradTilingData* td_;
    int64_t front_[8];
    int64_t cacheBegin_=-1,cacheEnd_=-1;
    bool valid_=false,crop_;
};
}
#endif
