"""
    logdnorm(; kwargs...)
    logdnorm(X; kwargs...)
    logdnorm!(X::Matrix{Q}; kwargs...) where {Q<:Float}
    logdnorm(mu, S; kwargs...)
    logdnorm!(mu::AbstractVector{Q}, S::Matrix{Q}; kwargs...) where {Q<:Float}
Normal log-density estimation.
    * `X` : X-data (n, p) used to estimate the mean `mu` and the covariance matrix `S`
        of the distribution. If `X` is not given, `mu, S` must be provided as arguments.
    * `mu` : Mean vector of the normal distribution. 
    * `S` : Covariance matrix of the normal distribution.
Keyword arguments:
    * `simpl` : Boolean. If `true`, the constant term and the determinant in the Normal density formula 
        are set to 1.

Compute the log-density of `X` (column space) assuming a normal distribution, and do predictions.

Data `X` can be univariate (p = 1) or multivariate (p > 1). See examples.

When `simple` = `true`, the function returns a 'pseudo' log-density that resumes to -dist2 / 2, 
where dist2 is the Mahalanobis squared distance to the center `mu`. This can for instance 
be useful when the number of columns (p) of `X` becomes too large to compute the true density. 

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie
mypath = dirname(dirname(pathof(JchemoData)))
db = joinpath(mypath, "data", "iris.jld2") 
@load db dat
@names dat
X = dat.X[:, 1:4] 
y = dat.X[:, 5]
tab(y) 

nlv = 2
model0 = fda(; nlv)
fit!(model0, X, y)
@head T = transf(model0, X)
n, p = size(T)

#### Probability density in the FDA score space (2-D): example of class Setosa 
s = y .== "setosa"
zT = T[s, :]
m = nro(zT)

#### Bivariate distribution
model = logdnorm()
fit!(model, zT)
fitm = model.fitm
@names fitm
fitm.U 
fitm.logdetS
@head pred = predict(model, zT).pred  # log-densities

# Direct syntax
mu = colmean(zT)
S = covm(zT, pweight(ones(m))) * m / (m - 1) # corrected cov. matrix
fitm = logdnorm(mu, S) ; 
@names fitm
fitm.U
fitm.logdetS

npoints = 2^7
lims = [(minimum(zT[:, j]), maximum(zT[:, j])) for j = 1:nlv]
x1 = LinRange(lims[1][1], lims[1][2], npoints)
x2 = LinRange(lims[2][1], lims[2][2], npoints)
z = mpar(x1 = x1, x2 = x2)
grid = reduce(hcat, z)
model = logdnorm()
fit!(model, zT)
res = predict(model, grid) ;
pred_grid = vec(res.pred)
d = exp.(pred_grid)
f = Figure(size = (600, 400))
ax = Axis(f[1, 1];  title = "Density for FDA scores (Iris - Setosa)", 
    xlabel = "Score 1", ylabel = "Score 2")
co = contour!(ax, grid[:, 1], grid[:, 2], d; levels = 10, labels = true)
scatter!(ax, T[:, 1], T[:, 2], color = :red, markersize = 5)
scatter!(ax, zT[:, 1], zT[:, 2], color = :blue, markersize = 5)
#xlims!(ax, -12, 12) ;ylims!(ax, -12, 12)
f

#### Univariate distribution
j = 1
x = zT[:, j]
model = logdnorm()
fit!(model, x)
pred = predict(model, x).pred
d = vec(exp.(pred)) 
f = Figure()
ax = Axis(f[1, 1]; xlabel = string("FDA-score ", j))
hist!(ax, x; bins = 30, normalization = :pdf)  # area = 1
scatter!(ax, x, d; color = :red)
f

x = zT[:, j]
npoints = 2^8
lims = [minimum(x), maximum(x)]
#delta = 5 ; lims = [minimum(x) - delta, maximum(x) + delta]
grid = LinRange(lims[1], lims[2], npoints)
model = logdnorm()
fit!(model, x)
pred_grid = predict(model, collect(grid)).pred 
d = vec(exp.(pred_grid)) 
f = Figure()
ax = Axis(f[1, 1]; xlabel = string("FDA-score ", j))
hist!(ax, x; bins = 30, normalization = :pdf)  # area = 1
lines!(ax, grid, d; color = :red)
f
```
""" 
logdnorm(; kwargs...) = JchemoModel(logdnorm, nothing, kwargs)

function logdnorm(X; kwargs...)
    logdnorm!(copy(ensure_mat(X)); kwargs...)
end

function logdnorm!(X::Matrix{Q}; kwargs...) where {Q<:Float}
    par = recovkw(ParLogdnorm, kwargs).par
    mu = colmean(X) 
    S = cov(X; corrected = true)
    U = cholesky!(Hermitian(S)).U    # cholesky! modifies S
    if par.simpl 
        logcst = Q(0)
        logdetS = Q(0)
    else
        p = nro(S)
        logcst = Q(-p / 2 * log(2 * pi))
        logdetS = Q(2 * sum(log, diag(U)))
    end
    Logdnorm(mu, U, logdetS, logcst, par)
end

function logdnorm(mu, S; kwargs...)
    logdnorm!(copy(vec(mu)), copy(ensure_mat(S)); kwargs...) 
end

function logdnorm!(mu::AbstractVector{Q}, S::Matrix{Q}; kwargs...) where {Q<:Float}
    par = recovkw(ParLogdnorm, kwargs).par
    U = cholesky!(Hermitian(copy(S))).U   # cholesky! modifies S
    if par.simpl 
        logcst = Q(0)
        logdetS = Q(0)
    else
        p = nro(S)
        logcst = Q(-p / 2 * log(2 * pi))
        logdetS = Q(2 * sum(log, diag(U)))
    end
    Logdnorm(mu, U, logdetS, logcst, par)
end

function predict(object::Logdnorm, X)
    X = ensure_mat(X)
    mu = reshape(object.mu, 1, length(object.mu))
    Z = (object.U' \ (X .- mu)')'
    logd = sum(abs2, Z; dims = 2)
    logd .= object.logcst .- object.logdetS ./ 2 .- logd ./ 2
    (pred = logd,)
end


    