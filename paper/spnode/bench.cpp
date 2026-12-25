// Included after the original C++ TES kernel. All methods use the same 5x5 solver.
#include <chrono>
static void lumped(const double *p,const double *u,Matrix& a){
    double h=std::pow(u[3],p[30]);
    double c[]={p[0],p[1],p[2],1.};
    auto link=[&](int i,int j,double g){
        a[i][j]+=g; a[j][i]+=g; a[i][i]-=g; a[j][j]-=g;
    };
    link(0,2,p[3]*(1+h*p[14])); link(0,3,p[4]*(1+h*p[15]));
    link(2,1,p[5]); link(2,3,p[6]); link(1,3,p[7]);
    double cool[]={p[11]*(1+h*p[16]),p[8],p[9],p[10]*(1+h*p[17])};
    double air[]={p[12]*(1+h*p[18]),0,0,p[13]};
    double cu=p[19]*u[2],alpha=p[31];
    double power[]={p[26]*u[4]+p[27]*u[6]+p[28]*u[9]+p[29]*u[5],
                    p[24]*u[8]+p[25]*u[5], p[21]*u[8]+p[22]*u[5]+p[23]*u[6],
                    cu*(1-20*alpha)+p[20]*u[7]};
    a[3][3]+=cu*alpha;
    for(int i=0;i<4;++i){
        a[i][i]-=cool[i]+air[i];
        a[i][4]=power[i]+cool[i]*u[1]+air[i]*u[0];
        for(auto &v:a[i])v*=5/c[i];
    }
}
static void sparse(const double *p,const double *u,Matrix& a){
    const int loss[]={2,6,7,3,4,5,8,9};
    for(int i=0;i<4;++i,p+=19){
        int k=0;
        for(int j=0;j<6;++j)if(j!=i){
            double g=p[k]+p[k+5]*u[3]; ++k;
            a[i][i]-=g;
            if(j<4)a[i][j]+=g;
            else a[i][4]+=g*u[5-j];
        }
        for(int j=0;j<8;++j)a[i][4]+=p[10+j]*u[loss[j]];
        a[i][i]+=p[18]*u[2];
        for(double& v:a[i])v*=5;
    }
}
static void common_flow(const Model& p,State& s,const double* r,Matrix& A,int body,const double* par){
    if(body==0){transfer(p,s,r,A);return;}
    double u[11]={};
    for(int j=0;j<10;++j)physical(r+7*j,u);
    for(double& x:u)x/=10;
    if(body==1)lumped(par,u,A);
    else sparse(par,u,A);
    exponential(A);
}
// INSERT_STEP
API void evaluate(int body,int mode,const Model& p,const double* par,int n,const double* r,
                  const double* w,const double* start,double *out,double *ns){
    State s={};
    if(mode==2)tes_init(p,s,r,w[0]);
    else if(mode==1)std::fill_n(s.x,4,w[0]);
    else std::copy_n(start,4,s.x);
    using C=std::chrono::steady_clock;
    for(int j=0;j<n;++j){
        const auto tick=ns?C::now():C::time_point{};
        if(mode==2){
            double row[16];
            common_step(p,s,r,w[j+1],row,body,par);
            std::copy_n(row+4,4,out);
        }else{
            Matrix A={};common_flow(p,s,r,A,body,par);
            push(A,s.x,true);s.elapsed++;
            if(mode==1)s.x[3]=w[j+1];
            std::copy_n(s.x,4,out);
        }
        if(ns)ns[j]=std::chrono::duration<double,std::nano>(C::now()-tick).count();
        out+=4;r+=70;
    }
}
