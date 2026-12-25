// Frozen TH + S + original TE readout. Double precision, no training dependencies.
// Parameter order is defined by spnode/calibrate.py and artifacts/spnode/layout.json.
#include <algorithm>
#include <cmath>
#include <cstring>
#define API extern "C" __declspec(dllexport)
using std::tanh;
using std::exp;

template<int I,int O> struct Dense {
    double W[O][I],bias[O];
    void operator()(const double *x,double *y) const {
        for(int j=0;j<O;++j){
            double v=bias[j];
            for(int i=0;i<I;++i)v+=W[j][i]*x[i];
            y[j]=v;
        }
    }
};
template<int I,int H,int O> struct Head {
    Dense<I,H> hidden;
    Dense<H,O> out;
    void operator()(const double *x,double *y) const {
        double a[H]; hidden(x,a);
        for(auto& h:a)h/=1.+exp(-h);
        out(a,y);
    }
};
struct Model {
    double log_cap[3],mean[10],sd[10],scale[8],em[2],es[2],rms[12],g_ref[14],p_ref[8];
    double logits[12],lo[3],hi[3],mod[12][4];
    Head<4,16,4> drive;
    Dense<19,48> first;
    Dense<48,48> second;
    Head<48,16,6> internal;
    Head<48,16,8> boundary;
    Head<48,32,8> loss;
    double current[48],side[8];
    double temp[2],mu[5],sig[5],coef[8][3],offset[8],gram[9],Q[16],R;
    double b[12],t,sigma,te[4];
};
struct State {
    double x[4],P[16],history[12],z[4],open[4],col[4],N,J,elapsed;
};
static_assert(sizeof(Model)==59016 && sizeof(State)==376);
API int tes_size(){return sizeof(Model);}
API int tes_state(){return sizeof(State);}

static void physical(const double *r,double *v){
    double w=std::abs(r[4])/1000., w2=w*w;
    double i2=(r[5]*r[5]+r[6]*r[6])/1e4,v2=(r[2]*r[2]+r[3]*r[3])/1e4;
    double a[]={r[0],r[1],i2,w,w2,v2,i2*w,i2*w2,v2/(w+.5),std::max(0.,-r[5])/100*w,
                (r[2]*r[5]+r[3]*r[6])/1e4};
    for(int i=0;i<11;++i)v[i]+=a[i];
}
API void tes_init(const Model& p,State& s,const double *r,double tw){
    s={};
    double v[11]={};physical(r,v);
    double X[]={1.,(r[0]-tw)/p.temp[0],(r[1]-tw)/p.temp[1],v[3],v[2],v[5],r[5]/100,v[10]};
    for(int i=0;i<5;++i)X[i+3]=(X[i+3]-p.mu[i])/p.sig[i];
    double off=0.;
    for(int i=0;i<8;++i){
        off+=X[i]*p.offset[i];
        for(int j=0;j<3;++j)s.x[j]+=X[i]*p.coef[i][j];
    }
    for(int i=0;i<4;++i)s.open[i]=s.x[i]+=tw;
    for(int i=0;i<3;++i)for(int j=0;j<3;++j)s.P[4*i+j]=p.gram[3*i+j];
    s.P[15]=p.R;
    s.z[1]=s.z[2]=off;s.col[0]=1.;
}

using Matrix=double[5][5];
static void multiply(const Matrix& a,const Matrix& b,Matrix& c){
    Matrix buf={};
    for(int i=0;i<5;++i)for(int k=0;k<5;++k)for(int j=0;j<5;++j)
        buf[i][j]+=a[i][k]*b[k][j];
    std::memcpy(c,buf,sizeof(buf));
}
// exp([5A,5b;0,0]) by scaling and squaring. ||reduced||_inf <= 1/2.
static void exponential(Matrix& a){
    double norm=0.;
    for(auto& row:a){double t=0.;for(auto x:row)t+=std::abs(x);norm=std::max(norm,t);}
    int n=0;
    while(norm>.5 && n<1024){norm*=.5;++n;}
    Matrix result={},term={};
    for(int i=0;i<5;++i)result[i][i]=term[i][i]=1.;
    double scale=std::ldexp(1.,-n);
    for(auto& row:a)for(auto& t:row)t*=scale;
    for(int m=1;m<=18;++m){
        multiply(term,a,term);
        for(int i=0;i<5;++i)for(int j=0;j<5;++j)result[i][j]+=(term[i][j]/=m);
    }
    for(int i=0;i<n;++i)multiply(result,result,result);
    std::memcpy(a,result,sizeof(result));
}
static void transfer(const Model& p,State& s,const double *r,Matrix& A){
    double v[11]={},x[10],h[4],q[4],input[19],z[48],a[48],g[14],loss[8];
    for(int i=0;i<10;++i)physical(r+7*i,v);
    for(auto& f:v)f/=10;
    for(int j=0;j<10;++j)x[j]=(v[j]-p.mean[j])/p.sd[j];
    const int hist[]={1,2,3,5},cur[]={0,1,2,3,5,8,9},basis[]={4,6,3,5,3,5,2,7};
    for(int i=0;i<7;++i)input[i]=x[cur[i]];
    for(int i=0;i<4;++i)h[i]=x[hist[i]];
    p.drive(h,q);
    for(int i=0;i<4;++i){
        double prev=h[i]+.5*tanh(q[i]),drive=prev;
        for(int j=0;j<3;++j){
            int k=3*i+j;
            double mod=0.;
            for(int l=0;l<4;++l)mod+=p.mod[k][l]*h[l];
            double tau=p.lo[j]+(p.hi[j]-p.lo[j])/(1.+exp(-p.logits[k]-1.5*tanh(mod/1.5)));
            double& m=s.history[k];
            if(s.elapsed==0.)m=drive;
            else m+=(drive-m)*(-std::expm1(-5/tau));
            input[7+k]=(prev-m)/p.rms[k];prev=m;
        }
    }
    const double slope=((r[64]-r[1])/4.5-p.em[1])/p.es[1],power=tanh((v[10]-p.em[0])/p.es[0]);
    p.first(input,a);
    for(int i=0;i<48;++i)a[i]=tanh(a[i]+p.current[i]*slope);
    p.second(a,z);for(auto& t:z)t=tanh(t);
    p.internal(z,g);p.boundary(z,g+6);p.loss(z,loss);
    for(int i=0;i<14;++i)g[i]=p.g_ref[i]*exp(4*tanh(g[i]/4));
    for(int i=0;i<8;++i)loss[i]=p.p_ref[i]*exp(4*tanh((loss[i]+.4*tanh(p.side[i]*power))/4))
                                     *std::max(0.,v[basis[i]])/p.scale[i];
    int k=0;
    for(int i=0;i<4;++i)for(int j=i+1;j<4;++j){
        A[i][j]=A[j][i]=g[k];A[i][i]-=g[k];A[j][j]-=g[k++];
    }
    for(int i=0;i<4;++i){
        int l=2*i;
        A[i][i]-=g[6+l]+g[7+l];
        A[i][4]=loss[l]+loss[l+1]+g[6+l]*v[0]+g[7+l]*v[1];
        double factor=i<3?5/exp(p.log_cap[i]):5.;
        for(auto& u:A[i])u*=factor;
    }
    exponential(A);
}
static void propagate(const double *f,const double *p,double *out){
    double t[16]={};
    for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int l=0;l<4;l++)
        t[i*4+j]+=f[i*4+l]*p[l*4+j];
    for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int l=0;l<4;l++)
        out[i*4+j]+=t[i*4+l]*f[j*4+l];
}
static void push(const Matrix& A,double *x,bool affine){
    double y[4]={};
    for(int i=0;i<4;++i){
        if(affine)y[i]=A[i][4];
        for(int j=0;j<4;++j)y[i]+=A[i][j]*x[j];
    }
    std::copy(y,y+4,x);
}
static double electrical(const Model& p,State& s,const double *r,double tw,double pm){
    const double rho=exp(-5./60);
    s.N*=rho;s.J*=rho;
    if(std::isfinite(tw)){
        double x[12]={1.},U=0.;
        for(int i=0;i<10;++i){
            const double *a=r+7*i;
            double w=a[4]/1000,d=a[5]/100,q=a[6]/100;
            U+=a[3];x[1]+=q;x[2]+=(q>0)-(q<0);x[4]+=w;
            x[5]+=w*d;x[6]+=w*d*d;x[7]+=w*q*q;x[8]+=w*d*d*d;x[9]+=w*d*q*q;
        }
        for(int j=1;j<10;++j)x[j]/=10;
        x[3]=(r[69]/100-r[6]/100)/4.5;
        x[10]=x[1]*(tw-20);x[11]=x[4]*(tw-20);
        double g=p.t*x[4],base=0.;
        for(int j=0;j<12;++j)base+=p.b[j]*x[j];
        s.N+=g*std::clamp(U/10-(base+g*(pm-tw)),-3*p.sigma,3*p.sigma);
        s.J+=g*g;
    }
    return s.N/(s.J+p.sigma*p.sigma/p.gram[0]);
}
// Each call emits D prior[4], TES[4], D physical state[4], S, electric score, m, open PM.
static void step(const Model& p,State& s,const double *r,double tw,double *y){
    Matrix A={};transfer(p,s,r,A);
    push(A,s.x,true);push(A,s.open,true);push(A,s.z,false);push(A,s.col,false);
    std::copy(s.x,s.x+4,y);
    double f[16],M[16],J[16]={},k[4];
    for(int i=0;i<4;++i)for(int j=0;j<4;++j)f[4*i+j]=A[i][j];
    std::copy(p.Q,p.Q+16,M);propagate(f,s.P,M);
    double innov=std::isfinite(tw)?tw-s.x[3]:0.,dz=s.z[3];
    for(int i=0;i<4;++i){
        k[i]=std::isfinite(tw)?M[4*i+3]/(M[15]+p.R):0.;
        J[5*i]=1.;J[4*i+3]-=k[i];
        s.z[i]-=k[i]*dz;
        y[8+i]=y[4+i]=s.x[i]+=k[i]*innov;
    }
    for(int i=0;i<4;++i)for(int j=0;j<4;++j)s.P[4*i+j]=p.R*k[i]*k[j];
    propagate(J,M,s.P);
    double pm=y[12]=s.x[0]+s.z[0],e=y[13]=electrical(p,s,r,tw,pm);
    double m=y[14]=s.col[0];y[15]=s.open[0];
    y[4]=pm+(m*p.te[0]+(1-m)*p.te[1])*(s.open[0]-pm)+(m*p.te[2]+(1-m)*p.te[3])*e;
    s.elapsed++;
}
API void tes_run(const Model& p,State& s,int n,const double *r,const double *tw,double *out){
    for(int i=0;i<n;++i)step(p,s,r+70*i,tw[i],out+16*i);
}
