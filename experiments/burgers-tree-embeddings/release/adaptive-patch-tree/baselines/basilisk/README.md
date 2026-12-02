# Classical adaptive-mesh baseline (Basilisk)

[Basilisk](http://basilisk.fr) is an open-source finite-volume code on adaptive quadtrees and octrees.
It is the classical adaptive-mesh solver every result here is compared with.

Build (needs gcc and make; no other dependencies):

    wget http://basilisk.fr/basilisk/basilisk.tar.gz && tar xzf basilisk.tar.gz
    cd basilisk/src && ln -s config.gcc config && make -k; cd ../..
    export BASILISK=$PWD/basilisk/src PATH=$PATH:$PWD/basilisk/src
    mkdir -p bin
    qcc -O2 -disable-dimensions burgers2d.c -o bin/burgers2d -lm
    qcc -O2 -disable-dimensions burgers3d.c -o bin/burgers3d -lm
    qcc -O2 -disable-dimensions shear.c     -o bin/shear     -lm
    qcc -O2 -disable-dimensions cylinder.c  -o bin/cylinder  -lm

Sources:
- `burgers.h`, `burgers2d.c`, `burgers3d.c`: Burgers benchmark. Second-order central-upwind finite volumes
  (`conservation.h`), implicit multigrid diffusion (`diffusion.h`), wavelet adaptation every step.
- `shear.c`: Navier-Stokes benchmark. Second-order centred projection solver (`navier-stokes/centered.h`),
  periodic quadtree, wavelet adaptation on the velocity every step.

- `cylinder.c`: cylinder benchmark. The same projection solver with embedded boundaries (`embed.h`) for the cylinder and the top wall.

Each run is one serial process (one CPU core). The study used the tarball downloaded 2026-11-30
(sha256 ab82d30e2825e9632580b7870e6be390fab656962a1667ccc0baac27d36261a5), gcc on aarch64.
