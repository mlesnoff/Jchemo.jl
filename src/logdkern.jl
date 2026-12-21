"""
    logdkern(; kwargs...)
    logdkern(X; kwargs...)
Gaussian kernel log-density estimation (KDE).
* `X` : X-data (n, p).
Keyword arguments:
* `h` : Define the bandwith, see examples. If `nothing`, the default value (see therafter) 
    is considered. If not, a scalr or vector (length p) of strictly positive values.
* `a` : Constant for the Scott's rule (default bandwith), see thereafter.

Compute the log-density of `X` (column space) by non parametric Gaussian kernels, and do predictions.

Data `X` can be univariate (p = 1) or multivariate (p > 1). In the last case, function `logdkern` 
implements a multiplicative (diagonal) kernel such as in Scott & Sain 2005 Eq.19.

The default bandwith is computed by:
* `h` = `a` * n^(-1 / (p + 4)) * colstd(`X`)
(`a` = 1 in Scott & Sain 2005).

**Note:**  Output `diagH` of `logdkern` is the diagonal of the kernel (diagonal) matrix, 
H, often noted "H^(1/2)" in other litterature (e.g., Wikipedia).

# References 
Scott, D.W., Sain, S.R., 2005. 9 - Multidimensional Density Estimation, in: Rao, C.R., Wegman, 
E.J., Solka, J.L. (Eds.), Handbook of Statistics, Data Mining and Data Visualization. 
Elsevier, pp. 229–261. https://doi.org/10.1016/S0169-7161(04)24009-3

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie
mypath = dirname(dirname(pathof(JchemoData)))
db = joinpath(mypath, "data", "iris.jld2") 
@load db dat
@names dat
X = dat.X[:, 1:4] 
y = dat.X[:, 5]
n = nro(X)
tab(y) 

nlv = 2
model0 = fda(; nlv)
fit!(model0, X, y)
@head T = transf(model0, X)
n, p = size(T)

#### Probability density in the FDA score space (2-D)

model = logdkern()
fit!(model, T) 
@names model.fitm
model.fitm.diagH  # diagonal of H
u = [1; 4; 150]
predict(model, T[u, :]).pred   # log-densities

h = .3
model = logdkern(; h)
fit!(model, T) 
model.fitm.diagH
predict(model, T[u, :]).pred

h = [.3; .1]
model = logdkern(; h)
fit!(model, T) 
model.fitm.diagH
predict(model, T[u, :]).pred

# Bivariate distribution
npoints = 2^7
nlv = 2
lims = [(minimum(T[:, j]), maximum(T[:, j])) for j = 1:nlv]
x1 = LinRange(lims[1][1], lims[1][2], npoints)
x2 = LinRange(lims[2][1], lims[2][2], npoints)
z = mpar(x1 = x1, x2 = x2)
grid = reduce(hcat, z)
model = logdkern() 
#model = logdkern(a = .5) 
#model = logdkern(h = .3) 
fit!(model, T) 

res = predict(model, grid) ;
pred_grid = vec(res.pred)
d = exp.(pred_grid)
f = Figure(size = (600, 400))
ax = Axis(f[1, 1];  title = "Density for FDA scores (Iris)", xlabel = "Score 1", 
    ylabel = "Score 2")
co = contour!(ax, grid[:, 1], grid[:, 2], pred_grid; levels = 10, labels = true)
scatter!(ax, T[:, 1], T[:, 2], color = :red, markersize = 5)
#xlims!(ax, -15, 15) ;ylims!(ax, -15, 15)
f

# Univariate distribution
x = T[:, 1]
model = logdkern() 
#model = logdkern(a = .5) 
#model = logdkern(h = .3) 
fit!(model, x) 
pred = predict(model, x).pred 
d = vec(exp.(pred)) 
f = Figure()
ax = Axis(f[1, 1])
hist!(ax, x; bins = 30, normalization = :pdf)  # area = 1
scatter!(ax, x, d; color = :red)
f

x = T[:, 1]
npoints = 2^8
lims = [minimum(x), maximum(x)]
#delta = 5 ; lims = [minimum(x) - delta, maximum(x) + delta]
grid = LinRange(lims[1], lims[2], npoints)
model = logdkern() 
#model = logdkern(a = .5) 
#model = logdkern(h = .3) 
fit!(model, x) 
pred_grid = predict(model, collect(grid)).pred 
d = vec(exp.(pred_grid)) 
f = Figure()
ax = Axis(f[1, 1])
hist!(ax, x; bins = 30, normalization = :pdf)  # area = 1
lines!(ax, grid, d; color = :red)
f
```
""" 
logdkern(; kwargs...) = JchemoModel(logdkern, nothing, kwargs)

function logdkern(X; kwargs...)
    X = ensure_mat(X)
    n, p = size(X)
    Q = eltype(X)
    par = recovkw(ParLogdkern{Q}, kwargs).par
    if n == 1   # particular case for discrimination only
        diagH = fill(Q(par.a * n^(-1 / (p + 4))), p)
    else
        if isnothing(par.h)
            diagH = Q.(par.a * n^(-1 / (p + 4)) * colstd(X))  # a = .9, 1.06
        else 
            if isa(par.h, Real)
                diagH = fill(Q(par.h), p)
            else
                diagH = Q.(par.h)
            end
        end
    end
    lognorm = -log(n) - (p / 2) * log(2π) - sum(log, diagH)
    Logdkern(X, diagH, lognorm, par)
end

"""
    predict(object::Logdkern, x)
Compute predictions from a fitted model.
* `object` : The fitted model.
* `x` : Data (vector) for which predictions are computed.
""" 
function predict(object::Logdkern, X)
    X = ensure_mat(X)
    n = nro(object.X)
    m = nro(X)
    pred = similar(X, m, 1)
    M = similar(object.X)
    z = similar(X, n)
    @inbounds for i in axes(X, 1)
        M .= (vrow(X, i:i) .- object.X) ./ object.diagH'
        z .= -0.5 .* rowsum(M .^ 2)
        zmax = maximum(z)
        pred[i, 1] = object.lognorm + zmax + log(sum(exp.(z .- zmax)))
    end
    (pred = pred,)
end



