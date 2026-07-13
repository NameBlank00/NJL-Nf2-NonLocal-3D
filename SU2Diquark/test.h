#ifndef __TEST_H
#define __TEST_H

#include "SU2Diquark/IntGSL.h"
#include "SU2Diquark/Integrator.h"

double integrate_x(double a, double b){
	return b*b/2 - a*a/2;
}

IntGSL<std::function<double(double)>> integ_k;

double integrate_x_num(double a, double b);

#endif