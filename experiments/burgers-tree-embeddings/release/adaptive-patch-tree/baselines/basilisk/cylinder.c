/**
Cylinder benchmark baseline (DFG 2D-2, Reynolds 100): incompressible Navier-Stokes on an adaptive quadtree
with embedded boundaries (Basilisk embed.h + navier-stokes/centered.h).

The 2.2 x 0.41 channel sits at the bottom of a 2.2 x 2.2 quadtree; the top wall and the cylinder are
embedded solids, the bottom wall is the domain boundary. Wavelet adaptation on the velocity and the
solid fraction every step.

Arguments: nu maxlevel minlevel tol tend outdir
Output: forces.txt with one line per step: t CD CL dp cells; stats.txt.
*/
#include "embed.h"
#include "navier-stokes/centered.h"
#include <time.h>

double NU = 1e-3, TOL = 1e-2, TEND = 8., H = 0.41, UM = 1.5;
int MAXLEVEL = 9, MINLEVEL = 4;
char OUTDIR[1024] = ".";
double t_start = 0.;
long cell_steps = 0, nsteps = 0, maxcells = 0;
face vector muv[];
FILE * ff = NULL;

static double now() {
  struct timespec ts; clock_gettime (CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9*ts.tv_nsec;
}
#define inflow(y) ((y) < H ? 4.*UM*(y)*(H - (y))/sq(H) : 0.)

u.n[left] = dirichlet (inflow(y));
u.t[left] = dirichlet (0.);
p[left] = neumann (0.);
pf[left] = neumann (0.);
u.n[right] = neumann (0.);
p[right] = dirichlet (0.);
pf[right] = dirichlet (0.);
u.n[bottom] = dirichlet (0.);
u.t[bottom] = dirichlet (0.);
u.n[embed] = dirichlet (0.);
u.t[embed] = dirichlet (0.);

static void geometry() {
  solid (cs, fs, intersection (H - y, sq(x - 0.2) + sq(y - 0.2) - sq(0.05)));
}

int main (int argc, char * argv[]) {
  if (argc < 7) { fprintf (stderr, "usage: see header\n"); return 1; }
  NU = atof(argv[1]); MAXLEVEL = atoi(argv[2]); MINLEVEL = atoi(argv[3]); TOL = atof(argv[4]); TEND = atof(argv[5]);
  strncpy (OUTDIR, argv[6], 1000);
  origin (0., 0.); L0 = 2.2;
  N = 1 << MINLEVEL;
  mu = muv;
  char name[1200]; sprintf (name, "%s/forces.txt", OUTDIR); ff = fopen (name, "w");
  t_start = now();
  run();
}

event properties (i++) {
  foreach_face() muv.x[] = fm.x[]*NU;
}

event init (t = 0) {
  int k = 0; astats s;
  do {
    geometry();
    foreach() { u.x[] = cs[] ? inflow(y) : 0.; u.y[] = cs[] ? 0.2*exp(-(sq(x - 0.35) + sq(y - 0.2))/sq(0.05))*sin(pi*y/H) : 0.; }
    s = adapt_wavelet ({cs, u}, (double[]){1e-3, TOL, TOL}, MAXLEVEL, MINLEVEL);
  } while ((s.nf || s.nc) && k++ < 20);
  geometry();
  foreach() { u.x[] = cs[] ? inflow(y) : 0.; u.y[] = cs[] ? 0.2*exp(-(sq(x - 0.35) + sq(y - 0.2))/sq(0.05))*sin(pi*y/H) : 0.; }
}

event forces (i++) {
  coord Fp = {0}, Fmu = {0};
  foreach (reduction(+:Fp) reduction(+:Fmu), nowarning)
    if (cs[] > 0. && cs[] < 1. && sq(x - 0.2) + sq(y - 0.2) < sq(0.1)) {       // cut cells of the cylinder only
      coord n, b;
      double area = embed_geometry (point, &b, &n)*Delta;
      double Fn = area*embed_interpolate (point, p, b);
      foreach_dimension() Fp.x += Fn*n.x;
      double mua = 0., fa = 0.;
      foreach_dimension() { mua += muv.x[] + muv.x[1]; fa += fs.x[] + fs.x[1]; }
      mua /= fa;
      coord dudn = embed_gradient (point, u, b, n);
      foreach_dimension() Fmu.x -= area*mua*(dudn.x*(sq(n.x) + 1.) + dudn.y*n.x*n.y);
    }
  long n = 0;
  foreach(reduction(+:n)) n++;
  cell_steps += n; nsteps++;
  if (n > maxcells) maxcells = n;
  double dp = interpolate (p, 0.15 - 1e-3, 0.2) - interpolate (p, 0.25 + 1e-3, 0.2);
  fprintf (ff, "%.8f %.8f %.8f %.8f %ld\n", t, 2.*(Fp.x + Fmu.x)/0.1, 2.*(Fp.y + Fmu.y)/0.1, dp, n);
}

event adapt (i++) {
  adapt_wavelet ({cs, u}, (double[]){1e-3, TOL, TOL}, MAXLEVEL, MINLEVEL);
  geometry();
}

event finish (t = TEND) {
  fclose (ff);
  char name[1200]; sprintf (name, "%s/stats.txt", OUTDIR);
  FILE * fp = fopen (name, "w");
  fprintf (fp, "solver_seconds %.6f\nsteps %ld\nmean_cells %.3f\nmax_cells %ld\n", now() - t_start, nsteps, cell_steps/(double) nsteps, maxcells);
  fclose (fp);
  return 1;
}
