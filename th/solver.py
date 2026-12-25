"""Float64 training step and optimizer for the TH reference training schedule."""
import math
from ctypes import CDLL, c_void_p, c_double, c_int
import torch
from .model import ROOT

lib=CDLL(str(ROOT/'zoh.dll'))
lib.forward.argtypes=[c_int,c_int,c_double]+[c_void_p]*4
lib.forward.restype=c_int
lib.backward.argtypes=[c_int,c_int,c_double]+[c_void_p]*8
lib.backward.restype=None

class Step(torch.autograd.Function):
    @staticmethod
    def forward(ctx,A,b,x):
        B,T=b.shape[:2]
        assert A.shape==(B,T,4,4) and b.shape==(B,T,4) and x.shape==(B,4)
        assert all(t.dtype==torch.float64 and not t.is_cuda for t in (A,b,x))
        A,b,x=A.contiguous(),b.contiguous(),x.contiguous()
        y=torch.empty_like(b)
        if lib.forward(B,T,5.0,A.data_ptr(),b.data_ptr(),x.data_ptr(),y.data_ptr()):
            raise FloatingPointError('invalid or extreme training rate')
        ctx.save_for_backward(A,b,x,y)
        return y
    @staticmethod
    def backward(ctx,dy):
        A,b,x,y=ctx.saved_tensors
        dy=dy.contiguous()
        da,db,dx=map(torch.empty_like,(A,b,x))
        lib.backward(*b.shape[:2],5.0,*(t.data_ptr() for t in (A,b,x,y,dy,da,db,dx)))
        return da,db,dx

def trajectory(model,u,x):
    A,b,_=model.system(u)
    return Step.apply(A,b,x)


class Adam:
    def __init__(self,spec):
        self.param_groups=spec
        self.k=0
        self.m=[]; self.v=[]
        for d in spec:
            d['params']=list(d['params'])
            self.m.append([torch.zeros_like(p) for p in d['params']])
            self.v.append([torch.zeros_like(p) for p in d['params']])
    def zero_grad(self,set_to_none=True):
        for group in self.param_groups:
            for p in group['params']:p.grad=None
    def step(self):
        self.k+=1
        with torch.no_grad():
            for m,v,d in zip(self.m,self.v,self.param_groups):
                g=[p.grad for p in d['params']]
                torch._foreach_lerp_(m,g,1-.9)
                torch._foreach_mul_(v,.999)
                torch._foreach_addcmul_(v,g,g,1-.999)
                denom=torch._foreach_sqrt(v)
                torch._foreach_div_(denom,math.sqrt(1-.999**self.k))
                torch._foreach_add_(denom,1e-8)
                torch._foreach_addcdiv_(d['params'],m,denom,-d['lr']/(1-.9**self.k))

class Schedule:
    def __init__(self,opt,n):
        self.opt=opt
        self.base=[d['lr'] for d in opt.param_groups]
        self.n=n
    def step(self):
        fac=.55+.45*math.cos(math.pi*self.opt.k/self.n)
        for lr,d in zip(self.base,self.opt.param_groups):d['lr']=fac*lr
