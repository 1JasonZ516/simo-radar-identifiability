"""V4-C continuous point/line/panel/curved-panel maps, with local-chart derivatives.

This first kernel is the direct free-space branch, with fixed calibration. Finite
visibility topology changes must be handled by a path adapter before deployment.
"""
from dataclasses import dataclass
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.spatial.transform import Rotation
from .operators import C0, _xyz

@dataclass
class Primitive:
    kind: str
    center: np.ndarray
    frame: np.ndarray | None = None
    lengths: object = None
    direction: object = None
    bend_m: float = 0.

    def __post_init__(self):
        if self.kind not in ('point','segment','panel','curved_panel'):raise ValueError('Unsupported primitive.')
        self.center=np.asarray(self.center,dtype=float).copy()
        if self.center.shape!=(3,) or not np.all(np.isfinite(self.center)):raise ValueError('Invalid centre.')
        self.frame=np.eye(3) if self.frame is None else np.asarray(self.frame,dtype=float).copy()
        if self.frame.shape!=(3,3) or not np.allclose(self.frame.T@self.frame,np.eye(3),atol=1e-12) or np.linalg.det(self.frame)<0:
            raise ValueError('A right-handed orthonormal frame is required.')
        self.lengths=np.asarray([] if self.lengths is None else self.lengths,dtype=float).copy()
        needed=0 if self.kind=='point' else 1 if self.kind=='segment' else 2
        if self.lengths.shape!=(needed,) or np.any(self.lengths<=0) or not np.all(np.isfinite(self.lengths)):
            raise ValueError('Positive full lengths in metres are required.')
        if not np.isfinite(self.bend_m):raise ValueError('Invalid curvature amplitude.')
        if self.kind=='segment':
            self.direction=np.asarray([0.,0.,1.] if self.direction is None else self.direction,dtype=float)
            if self.direction.shape!=(3,) or not np.all(np.isfinite(self.direction)) or np.linalg.norm(self.direction)==0:raise ValueError('Invalid direction.')
            self.direction=self.direction/np.linalg.norm(self.direction)

    @property
    def nparams(self): return {'point':3,'segment':6,'panel':8,'curved_panel':9}[self.kind]

    def tangent_frame(self):
        axis=np.eye(3)[np.argmin(np.abs(self.direction))]
        a=np.cross(self.direction,axis);a/=np.linalg.norm(a)
        return np.stack((a,np.cross(self.direction,a)),axis=1)

    def updated(self,delta):
        d=np.asarray(delta,dtype=float)
        if d.shape!=(self.nparams,) or not np.all(np.isfinite(d)):raise ValueError('Invalid local geometry step.')
        if self.kind=='point':return Primitive('point',self.center+d[:3])
        if self.kind=='segment':
            v=self.direction+self.tangent_frame()@d[3:5];v/=np.linalg.norm(v)
            return Primitive('segment',self.center+d[:3],lengths=self.lengths*np.exp(d[5]),direction=v)
        return Primitive(self.kind,self.center+d[:3],Rotation.from_rotvec(d[3:6]).as_matrix()@self.frame,
                         self.lengths*np.exp(d[6:8]),bend_m=self.bend_m+(d[8] if self.kind=='curved_panel' else 0.))

    def quadrature(self,order=16,convention='integrated'):
        if convention not in ('integrated','density'):raise ValueError('Declare integrated or density coefficients.')
        if int(order)!=order or order<1:raise ValueError('Positive integer quadrature order required.')
        P=self.nparams
        if self.kind=='point':
            return {'nodes':self.center[None,:], 'weights':np.ones(1),'normals':None,
                    'coordinates':np.zeros((1,0)), 'spatial_basis':np.ones((1,1)),
                    'node_jacobian':np.eye(3)[:,None,:], 'weight_jacobian':np.zeros((3,1)),
                    'normal_jacobian':None,'measure':1.}
        x,w=leggauss(order)
        if self.kind=='segment':
            offsets=.5*self.lengths[0]*x[:,None]*self.direction
            nodes=self.center+offsets;raw=w*self.lengths[0]/2
            ds=np.zeros((P,len(x),3));ds[:3]=np.eye(3)[:,None,:]
            for k in range(2):ds[3+k]=.5*self.lengths[0]*x[:,None]*self.tangent_frame()[:,k]
            ds[5]=offsets;draw=np.zeros((P,len(x)));draw[5]=raw
            coords=x[:,None];normals=dn=None;basis=np.stack((np.ones_like(x),np.sqrt(3)*x),axis=1)
        else:
            u,v=np.meshgrid(x,x,indexing='ij');u=u.ravel();v=v.ravel();base=np.outer(w,w).ravel()
            a,b=self.lengths;h=self.bend_m if self.kind=='curved_panel' else 0.
            local=np.stack((a*u/2,b*v/2,h*(u*u-1/3)),axis=1)
            nodes=self.center+local@self.frame.T
            q=4*h*u/a;nv=np.stack((-q,np.zeros_like(q),np.ones_like(q)),axis=1)
            scale=np.sqrt(1+q*q);unit=nv/scale[:,None];normals=unit@self.frame.T
            raw=base*a*b/4*scale;draw=np.zeros((P,len(u)))
            ds=np.zeros((P,len(u),3));ds[:3]=np.eye(3)[:,None,:];dn=np.zeros_like(ds)
            for k in range(3):
                ds[3+k]=np.cross(np.eye(3)[k],nodes-self.center)
                dn[3+k]=np.cross(np.eye(3)[k],normals)
            ds[6]=(a*u/2)[:,None]*self.frame[:,0];ds[7]=(b*v/2)[:,None]*self.frame[:,1]
            draw[6]=raw/(1+q*q);draw[7]=raw
            dnv=np.stack((q,np.zeros_like(q),np.zeros_like(q)),axis=1)
            dn[6]=((dnv-unit*np.sum(unit*dnv,axis=1)[:,None])/scale[:,None])@self.frame.T
            if self.kind=='curved_panel':
                ds[8]=(u*u-1/3)[:,None]*self.frame[:,2]
                draw[8]=raw*q*(4*u/a)/(1+q*q)
                dnv=np.stack((-4*u/a,np.zeros_like(q),np.zeros_like(q)),axis=1)
                dn[8]=((dnv-unit*np.sum(unit*dnv,axis=1)[:,None])/scale[:,None])@self.frame.T
            coords=np.stack((u,v),axis=1);basis=np.stack((np.ones_like(u),np.sqrt(3)*u,np.sqrt(3)*v),axis=1)
        area=float(np.sum(raw));darea=np.sum(draw,axis=1)
        if convention=='integrated':
            wt=raw/area;dw=draw/area-raw[None,:]*darea[:,None]/area**2
        else:wt=raw;dw=draw
        return {'nodes':nodes,'weights':wt,'normals':normals,'coordinates':coords,'spatial_basis':basis,
                'node_jacobian':ds,'weight_jacobian':dw,'normal_jacobian':dn,'measure':area}

class ContinuousOperator:
    """Chunked complex-amplitude operator with complete smooth local geometry JVP.

    Basis order is spatial outer / angular inner within each entity. VJP is real
    and initially uses checked JVP directions; its cost is explicitly counted.
    """
    def __init__(self,tx_m,rx_m,rf_hz,primitives,order=16,spatial_modes=1,
                 angular_modes=('constant',),convention='integrated',transfer=None,
                 obs_chunk=128,node_chunk=256):
        self.tx=_xyz(tx_m,'tx');self.rx=_xyz(rx_m,'rx')
        if self.tx.shape!=self.rx.shape:raise ValueError('Mismatched sensors.')
        self.rf=np.asarray(rf_hz,dtype=float)
        if self.rf.ndim!=1 or not len(self.rf) or np.any(self.rf<=0) or not np.all(np.isfinite(self.rf)):raise ValueError('Invalid RF frequencies.')
        self.primitives=list(primitives);self.order=int(order);self.spatial_modes=int(spatial_modes)
        self.angular_modes=tuple(angular_modes);self.convention=convention
        if not self.primitives or self.spatial_modes<1 or not self.angular_modes:raise ValueError('Empty representation.')
        if set(self.angular_modes)-{'constant','sum_angle','angle_product','frequency'}:raise ValueError('Unknown angle/frequency mode.')
        if 'frequency' in self.angular_modes and np.ptp(self.rf)==0:raise ValueError('Nonzero frequency bandwidth required.')
        self.M,self.K=len(self.tx),len(self.rf)
        self.transfer=np.array(np.broadcast_to(1.+0j if transfer is None else transfer,(self.M,self.K)),dtype=complex).ravel()
        if not np.all(np.isfinite(self.transfer)):raise ValueError('Nonfinite transfer.')
        self.obs_chunk=int(obs_chunk);self.node_chunk=int(node_chunk)
        if self.obs_chunk<1 or self.node_chunk<1:raise ValueError('Positive chunks required.')
        self.quads=[p.quadrature(self.order,convention) for p in self.primitives]
        for q in self.quads:
            if self.spatial_modes>q['spatial_basis'].shape[1]:raise ValueError('Spatial mode is unavailable for a primitive.')
            if q['normals'] is None and set(self.angular_modes)&{'sum_angle','angle_product'}:raise ValueError('No normal is defined for point/line angular modes.')
        self.per_entity=self.spatial_modes*len(self.angular_modes)
        self.shape=(self.M*self.K,len(self.primitives)*self.per_entity)
        self.nparams=sum(p.nparams for p in self.primitives)
        self.stats={'forward_calls':0,'adjoint_calls':0,'jvp_calls':0,'vjp_calls':0,'kernel_evaluations':0,'max_kernel_elements':0}

    def with_primitives(self,primitives):
        return ContinuousOperator(self.tx,self.rx,self.rf,primitives,self.order,self.spatial_modes,self.angular_modes,
                                  self.convention,self.transfer.reshape(self.M,self.K),self.obs_chunk,self.node_chunk)

    def _blocks(self,q):
        for i in range(0,self.shape[0],self.obs_chunk):
            for j in range(0,len(q['nodes']),self.node_chunk):
                yield slice(i,min(i+self.obs_chunk,self.shape[0])),slice(j,min(j+self.node_chunk,len(q['nodes'])))

    def _fields(self,q,ob,nb):
        idx=np.arange(ob.start,ob.stop);mi,ki=idx//self.K,idx%self.K;s=q['nodes'][nb]
        dt=s[None,:,:]-self.tx[mi,None,:];dr=s[None,:,:]-self.rx[mi,None,:]
        rt=np.linalg.norm(dt,axis=-1);rr=np.linalg.norm(dr,axis=-1)
        if np.any(rt<=0) or np.any(rr<=0):raise ValueError('Support meets sensor.')
        vt=dt/rt[:,:,None];vr=dr/rr[:,:,None];kappa=2*np.pi*self.rf[ki]/C0
        ker=self.transfer[ob,None]/(rt*rr)*np.exp(1j*kappa[:,None]*(rt+rr))
        if q['normals'] is None:zt=zr=np.zeros_like(rt)
        else:
            zt=-np.einsum('ojd,jd->oj',vt,q['normals'][nb]);zr=-np.einsum('ojd,jd->oj',vr,q['normals'][nb])
        modes=[]
        for mode in self.angular_modes:
            if mode=='constant':modes.append(np.ones_like(rt))
            elif mode=='sum_angle':modes.append(np.sqrt(1.5)*(zt+zr))
            elif mode=='angle_product':modes.append(3*zt*zr)
            else:modes.append(np.broadcast_to(((self.rf[ki]-(self.rf.max()+self.rf.min())/2)/(np.ptp(self.rf)/2))[:,None],rt.shape))
        self.stats['kernel_evaluations']+=ker.size;self.stats['max_kernel_elements']=max(self.stats['max_kernel_elements'],ker.size)
        return ker,np.stack(modes,axis=-1),vt,vr,rt,rr,zt,zr,kappa

    def forward(self,a):
        a=np.asarray(a,dtype=complex)
        if a.shape!=(self.shape[1],) or not np.all(np.isfinite(a)):raise ValueError('Invalid amplitudes.')
        out=np.zeros(self.shape[0],complex)
        for qi,q in enumerate(self.quads):
            aq=a[qi*self.per_entity:(qi+1)*self.per_entity].reshape(self.spatial_modes,-1)
            for ob,nb in self._blocks(q):
                ker,psi,*_=self._fields(q,ob,nb)
                resp=np.einsum('jb,bl,ojl->oj',q['spatial_basis'][nb,:self.spatial_modes],aq,psi)
                out[ob]+=np.sum(ker*resp*q['weights'][nb],axis=1)
        self.stats['forward_calls']+=1;return out

    def adjoint(self,z):
        z=np.asarray(z,dtype=complex)
        if z.shape!=(self.shape[0],) or not np.all(np.isfinite(z)):raise ValueError('Invalid observation vector.')
        out=np.zeros(self.shape[1],complex)
        for qi,q in enumerate(self.quads):
            val=np.zeros((self.spatial_modes,len(self.angular_modes)),complex)
            for ob,nb in self._blocks(q):
                ker,psi,*_=self._fields(q,ob,nb)
                val+=np.einsum('oj,ojl,jb,j,o->bl',ker.conj(),psi,q['spatial_basis'][nb,:self.spatial_modes],q['weights'][nb],z[ob])
            out[qi*self.per_entity:(qi+1)*self.per_entity]=val.ravel()
        self.stats['adjoint_calls']+=1;return out

    def jvp(self,delta,a):
        d=np.asarray(delta,dtype=float);a=np.asarray(a,dtype=complex)
        if d.shape!=(self.nparams,) or a.shape!=(self.shape[1],):raise ValueError('Invalid JVP shapes.')
        out=np.zeros(self.shape[0],complex);offset=0
        for qi,(p,q) in enumerate(zip(self.primitives,self.quads)):
            local=d[offset:offset+p.nparams];offset+=p.nparams
            ds=np.einsum('p,pjd->jd',local,q['node_jacobian']);dw=local@q['weight_jacobian']
            dn=None if q['normal_jacobian'] is None else np.einsum('p,pjd->jd',local,q['normal_jacobian'])
            aq=a[qi*self.per_entity:(qi+1)*self.per_entity].reshape(self.spatial_modes,-1)
            for ob,nb in self._blocks(q):
                ker,psi,vt,vr,rt,rr,zt,zr,kappa=self._fields(q,ob,nb)
                drt=np.einsum('ojd,jd->oj',vt,ds[nb]);drr=np.einsum('ojd,jd->oj',vr,ds[nb])
                dker=ker*(-drt/rt-drr/rr+1j*kappa[:,None]*(drt+drr))
                dp=np.zeros_like(psi)
                if dn is not None:
                    dvt=(ds[nb][None,:,:]-vt*drt[:,:,None])/rt[:,:,None]
                    dvr=(ds[nb][None,:,:]-vr*drr[:,:,None])/rr[:,:,None]
                    dzt=-np.einsum('ojd,jd->oj',dvt,q['normals'][nb])-np.einsum('ojd,jd->oj',vt,dn[nb])
                    dzr=-np.einsum('ojd,jd->oj',dvr,q['normals'][nb])-np.einsum('ojd,jd->oj',vr,dn[nb])
                    for l,mode in enumerate(self.angular_modes):
                        if mode=='sum_angle':dp[:,:,l]=np.sqrt(1.5)*(dzt+dzr)
                        elif mode=='angle_product':dp[:,:,l]=3*(dzt*zr+zt*dzr)
                basis=q['spatial_basis'][nb,:self.spatial_modes]
                resp=np.einsum('jb,bl,ojl->oj',basis,aq,psi);dresp=np.einsum('jb,bl,ojl->oj',basis,aq,dp)
                out[ob]+=np.sum((dker*resp+ker*dresp)*q['weights'][nb]+ker*resp*dw[nb],axis=1)
        self.stats['jvp_calls']+=1;return out

    def vjp(self,z,a):
        z=np.asarray(z,dtype=complex)
        if z.shape!=(self.shape[0],):raise ValueError('Invalid VJP observation.')
        out=np.array([np.real(np.vdot(z,self.jvp(e,a))) for e in np.eye(self.nparams)])
        self.stats['vjp_calls']+=1;return out
