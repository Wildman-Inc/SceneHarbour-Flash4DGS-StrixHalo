from stage3_train import *
torch.manual_seed(1)
z=np.load(ROOT/'research_data_neu3d/sear_steak_full/views_dense.npz')
m=load(ROOT/'outputs/neu3d_sear_steak_full/verified_4dgs.npz','cuda')
i=150;n=112;g=torch.tensor(pixel_grid(n),device='cuda')[32:80,32:80];c=torch.tensor(z['camera'][i],device='cuda');r=torch.tensor(z['rot'][i],device='cuda');t=torch.tensor(z['time'][i],device='cuda');tar=torch.tensor(z['images'][i,32:80,32:80],device='cuda')
def L(custom=True):return ((m.render(c,r,t,g,float(z['focal'][i]),n,custom=custom)-tar)**2).mean()
p=[m.beta,m.opacity];s=[a.detach().clone() for a in p]
v=L();gg=torch.autograd.grad(v,p)
print('base',float(v),'grad',[(float(x.min()),float(x.max()),float(x.norm()),float(x.abs().sum())) for x in gg])
for a,b in zip(p,gg):
 with torch.no_grad():a.add_(b,alpha=-1.)
print('manual gradient descent',float(L()))
with torch.no_grad():
 for a,b in zip(p,s):a.copy_(b)
opt=torch.optim.Adam(p,lr=.01)
for step in range(10):
 opt.zero_grad();v=L();v.backward();opt.step();print('Adam',step,float(v),'delta',[(float((a-b).abs().max()),float((a-b).abs().mean())) for a,b in zip(p,s)])
with torch.no_grad():
 for a,b in zip(p,s):a.copy_(b)
for custom in [True,False]:
 v=L(custom);grads=torch.autograd.grad(v,p);print('GRAD custom',custom,'loss',float(v),'norms',[float(x.norm()) for x in grads])
