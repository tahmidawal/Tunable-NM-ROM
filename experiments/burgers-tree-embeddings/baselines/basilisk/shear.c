/**
Navier-Stokes benchmark v1 baseline: incompressible double shear layer on an adaptive quadtree (Basilisk).

Second-order centred projection solver (navier-stokes/centered.h), periodic unit square, wavelet
adaptation on both velocity components every step.

Arguments: nu rho delta maxlevel minlevel tol uniform outdir
Output: leaves_K.bin per saved time K = 0..4 (t = 0.3 K): doubles x y Delta u v per leaf; stats.txt.
*/
#include "grid/quadtree.h"
#include "navier-stokes/centered.h"
#include <time.h>

double NU = 1e-4, RHO = 80., DELTA = 0.05, TOL = 1e-3;
int MAXLEVEL = 9, MINLEVEL = 5, UNIFORM = 0;
char OUTDIR[1024] = ".";
double t_out = 0., t_start = 0.;
long cell_steps = 0, nsteps = 0, maxcells = 0;
face vector muv[];

static double now() {
  struct timespec ts; clock_gettime (CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9*ts.tv_nsec;
}

double ux0 (double x, double y) { return y <= 0.5 ? tanh(RHO*(y - 0.25)) : tanh(RHO*(0.75 - y)); }
double uy0 (double x, double y) { return DELTA*sin(2.*pi*x); }

int main (int argc, char * argv[]) {
  if (argc < 9) { fprintf (stderr, "usage: see header\n"); return 1; }
  NU = atof(argv[1]); RHO = atof(argv[2]); DELTA = atof(argv[3]); MAXLEVEL = atoi(argv[4]); MINLEVEL = atoi(argv[5]);
  TOL = atof(argv[6]); UNIFORM = atoi(argv[7]); strncpy (OUTDIR, argv[8], 1000);
  origin (0., 0.); L0 = 1.;
  periodic (right); periodic (top);
  N = 1 << (UNIFORM ? MAXLEVEL : MINLEVEL);
  mu = muv;
  t_start = now();
  run();
}

event properties (i++) {
  foreach_face() muv.x[] = NU;
}

event init (t = 0) {
  if (!UNIFORM) {
    astats s; int k = 0;
    do {
      foreach() { u.x[] = ux0 (x, y); u.y[] = uy0 (x, y); }
      s = adapt_wavelet ((scalar *){u}, (double[]){TOL, TOL}, MAXLEVEL, MINLEVEL);
    } while ((s.nf || s.nc) && k++ < 30);
  }
  foreach() { u.x[] = ux0 (x, y); u.y[] = uy0 (x, y); }
}

event adapt (i++) {
  if (!UNIFORM)
    adapt_wavelet ((scalar *){u}, (double[]){TOL, TOL}, MAXLEVEL, MINLEVEL);
  long n = 0;
  foreach(reduction(+:n)) n++;
  cell_steps += n; nsteps++;
  if (n > maxcells) maxcells = n;
}

event output (t = 0.; t <= 1.2; t += 0.3) {
  double t0 = now();
  char name[1200]; sprintf (name, "%s/leaves_%d.bin", OUTDIR, (int) round (t/0.3));
  FILE * fp = fopen (name, "wb");
  foreach(serial) {
    double row[5] = {x, y, Delta, u.x[], u.y[]};
    fwrite (row, sizeof(double), 5, fp);
  }
  fclose (fp);
  t_out += now() - t0;
}

event finish (t = 1.2, last) {
  char name[1200]; sprintf (name, "%s/stats.txt", OUTDIR);
  FILE * fp = fopen (name, "w");
  fprintf (fp, "solver_seconds %.6f\nsteps %ld\nmean_cells %.3f\nmax_cells %ld\noutput_seconds %.6f\n",
	   now() - t_start - t_out, nsteps, cell_steps/(double) nsteps, maxcells, t_out);
  fclose (fp);
}
