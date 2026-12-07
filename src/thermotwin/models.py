"""Conservative input-conditioned thermal models, GRU, and controlled author TNN."""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from .data import metadata

EDGES=[(i,j) for i in range(4) for j in range(i+1,4)]

def affine_scan(Fs,qs,initial):
    """Inclusive associative prefix: (F2,q2) o (F1,q1). B,T,N,N."""
    f=Fs; q=qs; offset=1
    while offset<f.shape[1]:
        fnew=f[:,offset:]@f[:,:-offset]
        qnew=(f[:,offset:]@q[:,:-offset].unsqueeze(-1)).squeeze(-1)+q[:,offset:]
        f=torch.cat((f[:,:offset],fnew),dim=1)
        q=torch.cat((q[:,:offset],qnew),dim=1)
        offset*=2
    return (f@initial[:,None,:,None]).squeeze(-1)+q

class FeatureModel(nn.Module):
    def __init__(self,norm=None):
        super().__init__(); norm=norm or metadata('normalization')
        self.register_buffer('mean',torch.tensor(norm['mean'],dtype=torch.float32))
        self.register_buffer('std',torch.tensor(norm['std'],dtype=torch.float32))
    def features(self,u):
        x=torch.cat((u,(u[...,5:7]**2).sum(-1,keepdim=True),(u[...,2:4]**2).sum(-1,keepdim=True),u[...,4:5].abs()),-1)
        return (x-self.mean)/self.std

class ThermalModel(FeatureModel):
    def __init__(self,kind='structured',norm=None,width=32):
        super().__init__(norm); self.kind=kind
        self.integrator='euler' if kind=='structured_euler' else 'exponential'
        self.log_capacity=nn.Parameter(torch.zeros(3))
        if kind=='lptn':
            self.edge_raw=nn.Parameter(torch.full((14,),-1.))
            self.loss_raw=nn.Parameter(torch.full((4,3),-1.))
        else:
            self.net=nn.Sequential(nn.Linear(10,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,18))
            nn.init.normal_(self.net[-1].weight,std=.02); nn.init.constant_(self.net[-1].bias,-1.)
        E=torch.zeros(6,4)
        for k,(i,j) in enumerate(EDGES): E[k,i]=1; E[k,j]=-1
        self.register_buffer('incidence',E)
    def coefficients(self,u):
        C=torch.cat((torch.exp(self.log_capacity),torch.ones_like(self.log_capacity[:1])))
        if self.kind=='lptn':
            g=(F.softplus(self.edge_raw)+1e-5)*.002
            g=g.expand(*u.shape[:-1],14)
            losses=torch.stack((torch.ones_like(u[...,0]),(u[...,5:7]**2).sum(-1)/10000,(u[...,4]/5000)**2),-1)
            p=losses@F.softplus(self.loss_raw).T*.03
        else:
            raw=self.net(self.features(u))
            g=(F.softplus(raw[...,:14])+1e-5)*.002
            p=F.softplus(raw[...,14:])*.06
        return C,g[...,:6],g[...,6:].reshape(*u.shape[:-1],4,2),p
    def matrices(self,u):
        C,g,gb,p=self.coefficients(u)
        K=torch.einsum('...e,ei,ej->...ij',g,self.incidence,self.incidence)+torch.diag_embed(gb.sum(-1))
        A=-K/C[:,None]
        b=(p+(gb*u[...,:2].unsqueeze(-2)).sum(-1))/C
        return A,b
    def transitions(self,u,dt:float=.5):
        A,b=self.matrices(u)
        if self.integrator=='euler':
            return torch.eye(4,dtype=u.dtype,device=u.device)+dt*A,dt*b
        M=torch.cat((A,b.unsqueeze(-1)),-1)
        M=torch.cat((M,torch.zeros(*M.shape[:-2],1,5,device=u.device,dtype=u.dtype)),-2)
        E=torch.matrix_exp(dt*M)
        return E[...,:4,:4],E[...,:4,4]
    def forward(self,u,initial):
        f,q=self.transitions(u)
        return affine_scan(f,q,initial)

class FixedConductanceModel(ThermalModel):
    """Strict ablation: same heat-source MLP, input-independent conductance."""
    def __init__(self,norm=None,width=32):
        super().__init__('structured',norm,width)
        last=self.net[-1]
        replacement=nn.Linear(width,4)
        with torch.no_grad():
            replacement.weight.copy_(last.weight[-4:]);replacement.bias.copy_(last.bias[-4:])
        self.net[-1]=replacement
        self.edge_raw=nn.Parameter(torch.full((14,),-1.))
    def coefficients(self,u):
        C=torch.cat((torch.exp(self.log_capacity),torch.ones_like(self.log_capacity[:1])))
        g=((F.softplus(self.edge_raw)+1e-5)*.002).expand(*u.shape[:-1],14)
        p=F.softplus(self.net(self.features(u)))*.06
        return C,g[...,:6],g[...,6:].reshape(*u.shape[:-1],4,2),p

class GRUModel(FeatureModel):
    def __init__(self,norm=None):
        super().__init__(norm); self.initial=nn.Linear(4,64); self.gru=nn.GRU(10,64,batch_first=True); self.readout=nn.Linear(64,4)
    def forward(self,u,initial):
        h=torch.tanh(self.initial(initial/100)).unsqueeze(0)
        out,_=self.gru(self.features(u),h)
        return self.readout(out)*100
    def rollout_chunk(self,u,h):
        out,h=self.gru(self.features(u),h)
        return self.readout(out)*100,h

class TNNModel(FeatureModel):
    """Adapted from MIT-licensed TNN_pytorch.ipynb, pinned in third_party.
    Retains sigmoid conductance, abs loss, learned inverse capacities, Euler.
    Uses project features/splits; removes output clipping; outputs NEXT state.
    """
    def __init__(self,norm=None):
        super().__init__(norm)
        self.caps=nn.Parameter(torch.empty(4)); nn.init.normal_(self.caps,mean=-9.2,std=.5)
        self.conductance_net=nn.Sequential(nn.Linear(14,15),nn.Sigmoid())
        self.ploss=nn.Sequential(nn.Linear(14,16),nn.Tanh(),nn.Linear(16,4))
        adj=np.zeros((6,6),dtype=np.int64); ix=np.triu_indices(6,1); adj[ix]=np.arange(15); adj+=adj.T
        self.register_buffer('adj',torch.tensor(adj[:4]))
    def forward(self,u,initial):
        x=self.features(u); x=torch.cat((u[...,:2]/200,x[...,2:]),-1)
        state=initial/200; out=[]
        for k in range(u.shape[1]):
            z=torch.cat((x[:,k],state),-1)
            temps=torch.cat((state,u[:,k,:2]/200),-1)
            g=self.conductance_net(z); p=self.ploss(z).abs()
            flow=((temps.unsqueeze(1)-state.unsqueeze(-1))*g[:,self.adj]).sum(-1)
            state=state+.5*torch.exp(self.caps)*(flow+p)
            out.append(state*200)
        return torch.stack(out,dim=1)

def create_model(name,config=None):
    width=(config or {}).get('width',32)
    if name in ('structured','structured_euler','structured_reduced','lptn'):
        return ThermalModel(name,width=width)
    if name=='gru': return GRUModel()
    if name=='tnn': return TNNModel()
    if name=='fixed_conductance': return FixedConductanceModel(width=width)
    raise ValueError(f'Unknown model class: {name}')

@torch.no_grad()
def rollout(model,u,initial,chunk=2048):
    """Output includes t0. State/hidden continuity across every chunk."""
    dtype=next(model.parameters()).dtype
    state=torch.as_tensor(initial,dtype=dtype).unsqueeze(0); rows=[state.numpy()[0]]
    h=torch.tanh(model.initial(state/100)).unsqueeze(0) if isinstance(model,GRUModel) else None
    for start in range(0,len(u)-1,chunk):
        inp=torch.as_tensor(u[start:min(start+chunk,len(u)-1)],dtype=dtype).unsqueeze(0)
        if isinstance(model,GRUModel): pred,h=model.rollout_chunk(inp,h)
        else: pred=model(inp,state)
        rows.extend(pred.numpy()[0]); state=pred[:,-1]
    return np.array(rows)

@torch.no_grad()
def explain(model,u,T):
    dtype=next(model.parameters()).dtype; ut=torch.tensor(u,dtype=dtype)
    C,g,gb,p=[x.numpy() for x in model.coefficients(ut)]
    flows=np.zeros((4,4))
    for w,(i,j) in zip(g,EDGES): flows[i,j]=w*(T[j]-T[i]); flows[j,i]=-flows[i,j]
    boundary=gb*(np.array(u[:2])[None,:]-np.array(T)[:,None])
    rates={'source':p/C,'internal':flows/C[:,None],'boundary':boundary/C[:,None]}
    A,b=model.matrices(ut); A=A.numpy(); b=b.numpy()
    eig=np.linalg.eigvalsh(-np.sqrt(C)[:,None]*A/np.sqrt(C)[None,:])
    return {**{k:v.tolist() for k,v in rates.items()},'rhs':(A@T+b).tolist(),'capacity_relative':C.tolist(),
            'conductance_relative':g.tolist(),'contraction_rate_per_s':float(eig[0]),
            'time_constants_s':(1/eig).tolist(),'internal_balance_residual':float(flows.sum()),
            'contribution_residual':float(np.max(np.abs(rates['source']+rates['internal'].sum(1)+rates['boundary'].sum(1)-(A@T+b)))),
            'unit':'degC/s','interpretation':'model-internal effective contributions, not measured heat flux'}
