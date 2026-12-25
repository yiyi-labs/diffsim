// One stream. Joseph form even for the diagnostic constrained gain.
#include <cmath>
#include <algorithm>
#define API extern "C" __declspec(dllexport)
using Mat=double[16];
inline void propagate(const double* f,const double* p,double* out) {
    Mat t={};
    for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int l=0;l<4;l++)
        t[i*4+j]+=f[i*4+l]*p[l*4+j];
    for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int l=0;l<4;l++)
        out[i*4+j]+=t[i*4+l]*f[j*4+l];
}
// trace columns = predicted, filtered, gain, innovation, innovation variance
API void filter(int n,const double* f,const double* b,const double* d,const double* w,
                double* x,double* p,const double* q,const double* beta,double r,int mode,double* out) {
    for(int k=0;k<n;k++,f+=16,b+=4,out+=14) {
        Mat m;
        std::copy(q,q+16,m);
        if(beta[0]>=0){
            for(int i=0;i<4;i++)m[5*i]+=beta[0];
            for(int g=0;g<3;g++){
                double j[4];
                for(int i=0;i<4;i++){
                    auto v=d+k*60+20*g+i*5;
                    j[i]=v[4];
                    for(int l=0;l<4;l++)j[i]+=v[l]*x[l];
                }
                for(int i=0;i<4;i++)for(int l=0;l<4;l++)m[4*i+l]+=beta[g+1]*j[i]*j[l];
            }
        }
        propagate(f,p,m);
        for(int i=0;i<4;i++){
            out[i]=b[i];
            for(int j=0;j<4;j++)out[i]+=f[4*i+j]*x[j];
        }
        Mat a={};
        double *gain=out+8;
        bool has=std::isfinite(w[k]);
        out[12]=w[k]-out[3];out[13]=m[15]+r;
        for(int i=0;i<4;i++){
            gain[i]=(has && mode && (i || mode==1))? m[4*i+3]/out[13]:0.;
            out[i+4]=x[i]=out[i]+(has?gain[i]*out[12]:0.);
            a[5*i]=1.;
            a[4*i+3]-=gain[i];
        }
        for(int i=0;i<4;i++)for(int j=0;j<4;j++)p[4*i+j]=r*gain[i]*gain[j];
        propagate(a,m,p);
    }
}
API void products(int n,const double* f,const double* trace,double* states) {
    Mat cur={};
    for(int i=0;i<4;i++)cur[5*i]=1.;
    for(int k=0;k<n;k++,f+=16,states+=16){
        Mat pred={};
        for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int l=0;l<4;l++)
            pred[4*i+j]+=f[4*i+l]*cur[4*l+j];
        for(int i=0;i<4;i++)for(int j=0;j<4;j++)
            states[4*i+j]=cur[4*i+j]=pred[4*i+j]-(trace?trace[k*14+i+8]*pred[12+j]:0.);
    }
}