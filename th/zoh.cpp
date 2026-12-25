// CPU acceleration for exp(dt*[A b;0 0]) [x;1] in the training loop.
// Substep so ||dt A||_inf <= 1.5. Order 20 exponential remainder
// for the linear part < 4.4e-16. No state clipping or Euler training.
#include <cmath>
#include <algorithm>
#include <cstring>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
static constexpr int N=20;
using V=double[4];
inline void mul(const double *a,const double *x,double *y){
    for(int i=0;i<4;i++)y[i]=a[i*4]*x[0]+a[i*4+1]*x[1]+a[i*4+2]*x[2]+a[i*4+3]*x[3];
}
inline void tmul(const double *a,const double *x,double *y){
    for(int i=0;i<4;i++)y[i]=a[i]*x[0]+a[4+i]*x[1]+a[8+i]*x[2]+a[12+i]*x[3];
}
inline int parts(const double *a,double dt){
    double n=0;
    for(int i=0;i<4;i++){
        double r=0;
        for(int j=0;j<4;j++)r+=std::abs(a[i*4+j]);
        n=std::max(r,n);
    }
    if(!std::isfinite(n)||n*dt>1536)return -1;
    return std::max(1,int(std::ceil(n*dt/1.5)));
}
inline void step(const double *a,const double *b,const double *x,double h,V *v,double *out){
    for(int i=0;i<4;i++)v[0][i]=x[i];
    mul(a,v[0],v[1]);
    for(int i=0;i<4;i++){
        v[1][i]=(v[1][i]+b[i])*h;
        out[i]=v[0][i]+v[1][i];
    }
    for(int k=2;k<=N;k++){
        mul(a,v[k-1],v[k]);
        double s=h/k;
        for(int i=0;i<4;i++){v[k][i]*=s;out[i]+=v[k][i];}
    }
}
API int forward(int B,int T,double dt,const double *A,const double *b,const double *x0,double *y){
    V v[N+1];
    for(int i=0;i<B;i++){
        const double *x=x0+i*4;
        for(int j=0;j<T;j++,A+=16,b+=4,y+=4){
            int n=parts(A,dt);
            if(n<0)return -1;
            for(int p=0;p<n;p++){step(A,b,x,dt/n,v,y);x=y;}
        }
    }
    return 0;
}
API void backward(int B,int T,double dt,const double *A,const double *b,const double *x0,
                  const double *y,const double *dy,double *dA,double *db,double *dx){
    V v[N+1],tmp[1025];
    for(int i=0;i<B;i++){
        double *w=dx+4*i;
        for(int l=0;l<4;l++)w[l]=0;
        for(int j=T-1;j>=0;j--){
            int t=i*T+j;
            for(int l=0;l<4;l++)w[l]+=dy[4*t+l];
            const double *x=j==0?x0+4*i:y+4*(t-1);
            auto a=A+16*t;
            auto g=dA+16*t;
            int n=parts(a,dt);
            double h=dt/n;
            std::fill_n(g,16,0.);
            std::fill_n(db+4*t,4,0.);
            std::memcpy(tmp[0],x,sizeof(V));
            for(int p=1;p<n;p++)step(a,b+4*t,tmp[p-1],h,v,tmp[p]);
            for(int p=n-1;p>=0;p--){
                step(a,b+4*t,tmp[p],h,v,tmp[p+1]);
                V d,r;
                std::memcpy(d,w,sizeof(V));
                for(int k=N;k>0;k--){
                    double s=h/k;
                    for(int l=0;l<4;l++)d[l]*=s;
                    for(int l=0;l<4;l++)for(int m=0;m<4;m++)g[l*4+m]+=d[l]*v[k-1][m];
                    tmul(a,d,r);
                    if(k==1)for(int l=0;l<4;l++)db[t*4+l]+=d[l];
                    for(int l=0;l<4;l++)d[l]=w[l]+r[l];
                }
                std::memcpy(w,d,sizeof(V));
            }
        }
    }
}
