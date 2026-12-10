"""
    soplsrda(; kwargs...)
    soplsrda(Xbl, y; kwargs...)
    soplsrda(Xbl::Vector{AbstractMatrix{Q}}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
Discrimination by multiblock sequentially orthorgonalized PLSR (SOPLSR-DA).
* `Xbl` : List of blocks (vector of matrices) of X-data. For instance, output of function `mblock` from data (n, p).  
* `y` : Univariate class membership (n). Must be a vector of `String`.
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`).
Keyword arguments:
* `nlv` : Nb. latent variables (LVs; = scores) to compute. Can be a single integer (same nb. LVs for each block) 
    or a vector of integers (nb. LVs for each block).
* `prior` : Type of prior probabilities for class membership. Possible values are: `:prop` (proportionnal), 
    `:unif` (uniform), or a vector (of length equal to the number of classes) giving the prior weight for each class 
    (in case of vector, it must be sorted in the same order as `mlev(y)`).
* `scalx` : Symbol, or a vector of symbols (of length equal to the number of blocks), defining
    the column scaling in each block. Possible values are: `:none` (no scaling), `:std` (uncorrected STD), 
    `:prt` (Pareto) and `:mad` (MAD). If not a vector, the same value is applied to each block.

Same as PLSR-DA but the Ydummy (class dummy table Ydummy) predictions are computed from SOPLSR.

# References
Biancolillo, A., 2016. Method development in the area of multi-block analysis focused on food analysis. 
PhD. University of Copenhagen.

Biancolillo, A., Måge, I., Næs, T., 2015. Combining SO-PLS and linear discriminant analysis 
for multi-block classification. Chemometrics and Intelligent Laboratory Systems 141, 58–67. 
https://doi.org/10.1016/j.chemolab.2014.12.001

Menichelli et al., 2014. SO-PLS as an exploratory tool for path modelling. 
Food Quality and Preference, 36, 122-134.

# Examples
```julia
using Jchemo 

# Fictive data
X = [1. 2 3 4 5 7 100 ; 4 1 6 7 12 13 28 ; 12 5 6 13 3 1 5 ; 27 18 7 6 2 0 12 ; 
    12 11 28 7 1 25 2 ; 2 3 7 1 0 7 26 ; 14 12 101 4 3 7 10 ; 8 7 6 5 4 3 2 ; 
    12 27 30 40 5 28 31]
n = nro(X) 
y = ["1"; "2"; "1"; "2"; "1"; "2"; "1"; "2"; "2"] 
Xnew = X[1:3, [6 ; 5 ; 7 ; 3 ; 2 ; 1 ; 4]]
ynew = ["1"; "1"; "2"]

listbl = [1:3, 4, 5:7]
Xbl = mblock(X, listbl) 
Xblnew = mblock(Xnew, listbl) 
nbl = length(Xbl)
# End

nlv = [2, 1, 2]
#nlv = [2, 0, 2]
scalx = :none
#scalx = :std
model = soplsrda(; nlv, scalx) ;
fit!(model, Xbl, y)
fitm = model.fitm ;

@head T = fitm.fitm_emb.T
@head transf(fitm, Xbl)

Tnew = transf(fitm, Xblnew)

res = predict(fitm, Xblnew) ;
@names res 

res.posterior 

pred = res.pred
errp(pred, ynew)
```
"""
soplsrda(; kwargs...) = JchemoModel(soplsrda, nothing, kwargs)

function soplsrda(Xbl, y; kwargs...)
    Xbl = ensure_mat.(Xbl)
    y = ensure_vec(y)
    Q = eltype(Xbl[1])
    prior = recovkw(ParSoplsda{Q}, kwargs).par.prior
    weights = pweightcla(Q, y; prior)
    soplsrda(Xbl, y, weights; kwargs...)
end

function soplsrda(Xbl::Vector{AbstractMatrix{Q}}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    par = recovkw(ParSoplsda{Q}, kwargs).par
    res = dummy(Q, y)
    ni = tab(y).n
    priors = aggsumv(weights.values, y).val  # output not used, only for information
    fitm_emb = soplsr(Xbl, res.Y, weights; kwargs...)
    par.nlv = fitm_emb.par.nlv
    Soplsrda(fitm_emb, ni, priors, res.lev, par)
end

""" 
    transf(object::Union{Soplsrda, Soplsprobda}, Xbl)
Compute latent variables (LVs; = scores) from a fitted model.
* `object` : The fitted model.
* `Xbl` : A list of blocks (vector of matrices) of X-data for which LVs are computed.
* `nlv` : Nb. LVs to compute.
""" 
transf(object::Union{Soplsrda, Soplsprobda}, Xbl) = transf(object.fitm_emb, Xbl)

"""
    predict(object::Soplsrda, Xbl)
Compute Y-predictions from a fitted model.
* `object` : The fitted model.
* `Xbl` : A list of blocks (vector of matrices) of X-data for which predictions are computed.
""" 
function predict(object::Soplsrda, Xbl)
    m = nro(Xbl[1])
    res = predict(object.fitm_emb, Xbl)
    v =  mapslices(argmax, res.pred; dims = 2)  # if equal, argmax takes the first
    pred = reshape(recod_indbylev(vec(v), object.lev), m, 1)
    (pred = pred, posterior = res.pred)
end


