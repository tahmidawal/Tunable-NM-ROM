"""Pre-flight estimates in bytes, excluding the runtime reserve."""
def footprint(cfg,method,n,m,role):
    d=cfg['d']
    wall=cfg['name'].startswith('Burgers')
    components=1 if wall or d==4 else d
    frames=cfg['outputs']+int(d!=4)
    unit=(n+int(wall))**d*8
    source=(m+int(wall))**d*8
    buffers={'dense output':frames*components*unit}
    if d!=4:
        buffers['initial field']=components*source
    if role=='model':
        if wall:
            buffers['tile allowance']=3*1024**3
        elif d==4:
            buffers['factors and tile allowance']=2*1024**3
        elif cfg.get("tiled"):
            buffers["slabs and Fourier coefficients"]=4*1024**3
        elif d==3:
            buffers['three complex frame workspaces']=6*d*unit
        else:
            buffers['complex FFT and frame workspaces']=(2 if 'shear' in cfg['name'] else 10)*unit
    else:
        if m!=n:
            buffers['coarse fields']=frames*components*source
            if d==4 and n>=192:
                buffers['last transform input and transpose']=2*frames*m*(n//32)*n**2*8
            else:
                buffers['scalar-frame transfer scratch']=2*unit
        # Conservative work allowances in scalar grids. These are reservations,
        # not assertions about XLA buffer reuse or measured allocation failures.
        grids=(20 if wall else 10 if d==4 else 42 if d==3 else 32)
        if d==4 and m!=n and n>=192:
            # Solver and interpolation workspaces are never live together.
            solver=(grids+frames)*source
            buffers["solver excess above transfer peak"]=max(0,solver-sum(buffers.values()))
        else:
            buffers["solver workspace estimate"]=grids*source
    return dict(bytes=buffers,total=sum(buffers.values()),limit=133_000_000_000)
