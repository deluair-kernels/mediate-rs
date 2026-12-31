clear all
set more off
import delimited using "input.csv", clear asdouble
recast double t m y
timer clear 1
timer on 1
quietly mediate (y) (m) (t)
timer off 1
quietly timer list 1
scalar elapsed = r(t1)*1000
matrix b = e(b)
matrix V = e(V)
file open receipt using "stata.txt", write replace
file write receipt %24.17g (elapsed)
foreach j in 3 2 1 {
    file write receipt " " %24.17g (b[1,`j'])
}
foreach j in 3 2 1 {
    file write receipt " " %24.17g (sqrt(V[`j',`j']))
}
file write receipt _n (c(stata_version)) _n (c(SE)) _n
file close receipt
