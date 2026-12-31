suppressPackageStartupMessages(library(data.table))
d <- fread("input.csv", nThread=8)
start <- proc.time()[["elapsed"]]
a <- lm(m ~ t, d)
b <- lm(y ~ t*m, d)
influence <- function(fit) {
    X <- model.matrix(fit)
    (X * residuals(fit)) %*% solve(crossprod(X))
}
A <- influence(a)
B <- influence(b)
delta <- coef(a)[2]
slope <- sum(coef(b)[3:4])
nie <- slope * delta
nde <- coef(b)[2] + coef(b)[4] * coef(a)[1]
i <- slope * A[,2] + delta * (B[,3]+B[,4])
j <- B[,2] + coef(b)[4] * A[,1] + coef(a)[1] * B[,4]
out <- c(nie+nde,nde,nie,sqrt(colSums(cbind(i+j,j,i)^2)))
elapsed <- (proc.time()[["elapsed"]]-start)*1000
cat(sprintf("%.17g", c(elapsed,out)), "\n")
