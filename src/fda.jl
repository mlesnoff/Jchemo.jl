"""
    fda(; kwargs...)
    fda(X, y; kwargs...)
    fda(X::AbstractMatrix{Q}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
    fda!(X::AbstractMatrix{Q}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
Factorial discriminant analysis (FDA).
* `X` : X-data (n, p).
* `y` : y-data (n) (class membership).
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`).
Keyword arguments:
* `nlv` : Nb. of discriminant components.
* `lb` : Ridge regularization parameter "lambda". Can be used when `X` has collinearities. 
* `prior` : Type of prior probabilities for class membership. Possible values are: `:prop` (proportionnal), 
    `:unif` (uniform), or a vector (of length equal to the number of classes) giving the prior weight for each class 
    (in case of vector, it must be sorted in the same order as `mlev(y)`).
* `scalx` : Symbol defining the column scaling of `X`. Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD).

FDA by eigen factorization of Inverse(W) * B, where W is the "Within"-covariance matrix (pooled over the classes), 
and B the "Between"-covariance matrix.

The function maximizes the consensus:
* p'Bp / p'Wp 
i.e. max p'Bp with constraint p'Wp = 1. Vectors p (columns of `V`) are the linear discrimant coefficients 
often referred to as "LD".

If `X` is ill-conditionned, a ridge regularization can be used:
* If `lb` > 0, W is replaced by W + `lb` * I, where I is the Idendity matrix.

The low-level function method (i.e. having argument `weights`) requires to set as input a vector of observation 
weights. In that case, argument `prior` has no effect: the class prior probabilities (output `priors`) are always 
computed by summing the observation weights by class.

In the high-level methods (no argument `weights`), argument `prior` defines how are preliminary computed the 
observation weights (see function `pweightcla`) that are then given as input in the hidden low level method.

**Note:** For highly unbalanced classes, it may be recommended to define equal class weights ('prior = :unif').

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie 
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/iris.jld2") 
@load db dat
@names dat
@head dat.X
X = dat.X[:, 1:4]
y = dat.X[:, 5]
n = nro(X)
ntest = 30
s = samprand(n, ntest) 
Xtrain = X[s.train, :]
ytrain = y[s.train]
Xtest = X[s.test, :]
ytest = y[s.test]
tab(ytrain)
tab(ytest)

nlv = 2
model = fda(; nlv)
#model = fdasvd(; nlv)
fit!(model, Xtrain, ytrain)
@names model
@names model.fitm
fitm = model.fitm ;

lev = fitm.lev
nlev = length(lev)
fitm.priors
aggsumv(fitm.weights.values, ytrain)

@head fitm.T 
@head transf(model, Xtrain)
@head transf(model, Xtest)

# X-loadings matrix
# = coefficients of the linear discriminant function
# = "LD" of function lda of the R package MASS
fitm.V
fitm.V' * fitm.V

# Explained variance computed by weighted PCA of the class centers 
# in transformed scale
summary(model).explvarx

# Projections of the class centers to the score space
ct = fitm.Tcenters 
f, ax = plotxy(fitm.T[:, 1], fitm.T[:, 2], ytrain; ellipse = true, title = "FDA",
    xlabel = "Score-1", ylabel = "Score-2")
scatter!(ax, ct[:, 1], ct[:, 2], marker = :star5, markersize = 15, color = :red)  # see available_marker_symbols()
f
```
""" 
fda(; kwargs...) = JchemoModel(fda, nothing, kwargs)

function fda(X, y; kwargs...)
    X = ensure_mat(X)
    y = ensure_vec(y)
    Q = eltype(X)
    prior = recovkw(ParFda{Q}, kwargs).par.prior
    weights = pweightcla(Q, y; prior)
    fda(X, y, weights; kwargs...)
end

fda(X::AbstractMatrix{Q}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; 
    kwargs...) where {Q<:Float} = fda!(copy(ensure_mat(X)), y, weights; kwargs...)

function fda!(X::AbstractMatrix{Q}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
    par = recovkw(ParFda{Q}, kwargs).par
    @assert par.lb >= 0 "Argument 'lb' must ∈ [0, Inf[."
    n, p = size(X)
    # Centering and scaling
    csx = cscale(X, weights; centrx = :mean, scalx = par.scalx)
    transf!(csx, X)
    # End
    resW = matW(X, y, weights)
    ni = resW.ni
    priors = aggsumv(weights.values, y).val  # output not used, only for information    
    lev = resW.lev
    nlev = length(lev)
    nlv = min(n, p, nlev - 1, par.nlv)
    par.nlv = nlv
    resW.W .*= n / (n - nlev)    # unbiased estimate
    # Regularization
    if par.lb > 0
        resW.W .+= par.lb .* I(p)    # @. does not work with I
    end
    # End
    resB = matB(X, y, weights)
    # W^-1 * B(p, p) = cholesky(Hermitian(W)) \ B
    # is not symmetric
    F = cholesky(Hermitian(resW.W))
    fitm = eigen!(F \ resB.B; sortby = x -> -abs(x))
    nlv = min(par.nlv, n, p, nlev - 1)
    V = real.(vcol(fitm.vectors, 1:nlv))
    eig = real.(fitm.values)
    sstot = sum(eig)
    norm_P = sqrt.(diag(V' * resW.W * V))
    fscale!(V, norm_P)
    T = X * V
    Tcenters = resB.ct * V
    Fda(T, V, Tcenters, eig, sstot, resW.W, ni, priors, lev, csx, weights, par)
end

"""
    summary(object::Fda)
Summarize the fitted model.
* `object` : The fitted model.
* `X` : The X-data that was used to fit the model.
""" 
function Base.summary(object::Fda)
    nlv = nco(object.T)
    eig = object.eig[1:nlv]
    pvar =  eig ./ sum(object.eig)
    cumpvar = cumsum(pvar)
    explvarx = DataFrame(nlv = collect(1:nlv), var = eig, pvar = pvar, cumpvar = cumpvar)
    (explvarx = explvarx,)    
end

