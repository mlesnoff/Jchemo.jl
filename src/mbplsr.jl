"""
    mbplsr(; kwargs...)
    mbplsr(Xbl, Y; kwargs...)
    mbplsr(Xbl::Vector{AbstractMatrix{Q}}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    mbplsr!(Xbl::Vector{AbstractMatrix{Q}}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
Multiblock PLSR (MBPLSR).
* `Xbl` : List of blocks (vector of matrices) of X-data. For instance, output of function `mblock` from data (n, p).  
* `Y` : Y-data (n, q).
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`).
Keyword arguments:
* `nlv` : Nb. global latent variables (LVs; = scores) to compute.
* `scalx` : Symbol, or a vector of symbols (of length equal to the number of blocks), defining
    the column scaling in each block (before the block scaling). Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD). If not a vector, the same value
    is applied to each block.
* `scaly` : Symbol defining the column scaling of `Y`. Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD).
* `bscal` : Type of block scaling. See function `blockscal` for possible values.
    The block scales are computed after the column centering, and eventual scaling, in each block.

This function runs a PLSR on {X, `Y`} where X is the horizontal concatenation of the blocks in `Xbl`. The function 
returns the same global LVs and predictions as function `mbplswest`, but is much faster.

Function `summary` returns: 
* `explvarx` : Proportion of the total X inertia (squared Frobenious norm) explained by the global LVs.
* `rvxbl2t` : RV coefficients between each block and the global LVs.
* `rdxbl2t` : Rd coefficients between each block (= Xbl[k]) and the global LVs.
* `corx2t` : Correlation between the X-variables and the global LVs.  

# Examples
```julia
using Jchemo, JchemoData, JLD2
mypath = dirname(dirname(pathof(JchemoData)))
db = joinpath(mypath, "data", "ham.jld2") 
@load db dat
@names dat 
X = dat.X
Y = dat.Y
y = Y.c1
group = dat.group
listbl = [1:11, 12:19, 20:25]
s = 1:6
Xbltrain = mblock(X[s, :], listbl)
ytrain = y[s]
Xbltest = mblock(rmrow(X, s), listbl)
ytest = rmrow(y, s) 
ntrain = nro(ytrain) 
ntest = nro(ytest) 
ntot = ntrain + ntest 
(ntot = ntot, ntrain , ntest)

nlv = 3
bscal = :frob
model = mbplsr(; nlv, bscal)
fit!(model, Xbltrain, ytrain)
@names model 
fitm = model.fitm ;
@names fitm 
typeof(fitm.fitm)
@names fitm.fitm

@head transf(model, Xbltrain)
@head fitm.fitm.T

transf(model, Xbltest)

res = predict(model, Xbltest)
res.pred 
rmsep(res.pred, ytest)

res = summary(model, Xbltrain) ;
@names res 
res.explvarx
res.rvxbl2t
res.rdxbl2t
res.corx2t 

## This MBPLSR can also be implemented with function 'pip'

model1 = blockscal(; centrx = :mean, bscal) ;
model2 = mbconcat()
model3 = plskern(; nlv) ;
model = pip(model1, model2, model3)
fit!(model, Xbltrain, ytrain)

mod_3 = model.model[3] ;
typeof(mod_3) 
@names mod_3 
@names mod_3.fitm

@head transf(model, Xbltrain)
@head mod_3.fitm.T 

transf(model, Xbltest)

predict(model, Xbltest).pred 

## And a sparse MB PLSR as follows

meth = :soft ; nvar = 2
model1 = blockscal(; centrx = :mean, bscal) ;
model2 = mbconcat()
model3 = splsr(; nlv, meth, nvar) ;
model = pip(model1, model2, model3)
fit!(model, Xbltrain, ytrain)

mod_3 = model.model[3] ;
typeof(mod_3) 
@names mod_3 
@names mod_3.fitm

mod_3.fitm.sellv
mod_3.fitm.sel

@head transf(model, Xbltrain)
@head mod_3.fitm.T 

transf(model, Xbltest)

predict(model, Xbltest).pred 
```
"""
mbplsr(; kwargs...) = JchemoModel(mbplsr, nothing, kwargs)

function mbplsr(Xbl, Y; kwargs...)
    Xbl = ensure_mat.(Xbl)
    Y = ensure_mat(Y)
    n = nro(Xbl[1])
    mbplsr(Xbl, Y, pweight(ones(eltype(Xbl[1]), n)); kwargs...)
end

function mbplsr(Xbl::Vector{AbstractMatrix{Q}}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    nbl = length(Xbl)  
    vXbl = list(Matrix{Q}, nbl)
    @inbounds for k in eachindex(Xbl)
        vXbl[k] = copy(Xbl[k])
    end
    mbplsr!(vXbl, copy(ensure_mat(Y)), weights; kwargs...)
end

function mbplsr!(Xbl::Vector{AbstractMatrix{Q}}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    par = recovkw(ParMbplsr{Q}, kwargs).par
    n = nro(Y)
    pbl = nco.(Xbl)
    ptot = sum(pbl)
    nlv = min(n, ptot, par.nlv)
    par.nlv = nlv
    # Xbl: column centering and scaling, and block scaling
    fitm_bl = blockscal(Xbl, weights; centrx = :mean, scalx = par.scalx, bscal = par.bscal)
    transf!(fitm_bl, Xbl)
    X = fconcat(Xbl)
    # End
    fitm = plskern(X, Y, weights; nlv, scalx = :none, scaly = par.scaly)
    Mbplsr(fitm, fitm_bl, weights, par)
end

""" 
    transf(object::Mbplsr, Xbl)
    transf(object::Mbplsr, Xbl, nlv::Int)
Compute latent variables (LVs; = scores) from a fitted model.
* `object` : The fitted model.
* `Xbl` : A list of blocks (vector of matrices) of X-data for which LVs are computed.
* `nlv` : Nb. LVs to compute.
""" 
function transf(object::Mbplsr, Xbl)
    vXbl = transf(object.fitm_bl, Xbl)    
    fconcat(vXbl) * object.fitm.R 
end

function transf(object::Mbplsr, Xbl, nlv::Int)
    nlv = min(nlv, object.par.nlv)
    vXbl = transf(object.fitm_bl, Xbl)    
    fconcat(vXbl) * vcol(object.fitm.R, 1:nlv) 
end

"""
    predict(object::Mbplsr, Xbl)
    predict(object::Mbplsr, Xbl, nlv::Union{Int, AbstractVector{Int}})
Compute Y-predictions from a fitted model.
* `object` : The fitted model.
* `Xbl` : A list of blocks (vector of matrices) of X-data for which predictions are computed.
* `nlv` : Nb. LVs, or collection of nb. LVs, to consider. 
""" 
predict(object::Mbplsr, Xbl) = predict(object, Xbl, object.par.nlv)

function predict(object::Mbplsr, Xbl, nlv::Union{Int, AbstractVector{Int}})
    vXbl = transf(object.fitm_bl, Xbl)
    pred = predict(object.fitm, fconcat(vXbl), nlv).pred
    if length(nlv) == 1 ; pred = pred[1] ; end
    (pred = pred, nlv)
end

function predict2(object::Mbplsr, Xbl, nlv::Union{Int, AbstractVector{Int}})
    Q = eltype(Xbl[1][1, 1])
    a = object.par.nlv
    if isa(nlv, Int)
        nlv = min(nlv, a)
    else
        nlv = min(minimum(nlv), a):min(maximum(nlv), a)
    end
    le_nlv = length(nlv)
    T = transf(object, Xbl)
    pred = list(Matrix{Q}, le_nlv)
    @inbounds for i in eachindex(nlv)
        znlv = nlv[i]
        W = Diagonal(object.csy.scales)
        beta = vcol(object.fitm.C, 1:znlv)'
        int = object.csy.centers'
        pred[i] = int .+ vcol(T, 1:znlv) * beta * W 
    end 
    if le_nlv == 1 ; pred = pred[1] ; end
    (pred = pred, nlv)
end

"""
    summary(object::Mbplsr, Xbl)
Summarize the fitted model.
* `object` : The fitted model.
* `Xbl` : The X-data that was used to fit the model.
""" 
function Base.summary(object::Mbplsr, Xbl)
    Q = eltype(Xbl[1][1, 1])
    n, nlv = size(object.fitm.T)
    nbl = length(Xbl)
    # Xbl: column centering and scaling, and block scaling
    vXbl = transf(object.fitm_bl, Xbl)
    X = fconcat(vXbl)
    # Proportion of the total X-inertia explained by each global LV
    ssk = zeros(Q, nbl)
    @inbounds for k in eachindex(Xbl)
        ssk[k] = frob2(vXbl[k], object.weights)
    end
    tt = object.fitm.TT
    tt_adj = (colnorm(object.fitm.V).^2) .* tt  # tt_adj[a] = p[a]'p[a] * tt[a]
    pvar = tt_adj / sum(ssk)
    cumpvar = cumsum(pvar)
    xvar = tt_adj / n    
    explvarx = DataFrame(nlv = collect(1:nlv), var = xvar, pvar = pvar, cumpvar = cumpvar)
    # RV between each Xk and the global LVs
    nam = string.("lv", 1:nlv)
    z = zeros(Q, nbl, nlv)
    for k in eachindex(Xbl), a = 1:nlv
        z[k, a] = rv(vXbl[k], object.fitm.T[:, a], object.weights) 
    end
    rvxbl2t = DataFrame(z, nam)
    # Rd between each Xk and the global LVs
    z = zeros(Q, nbl, nlv)
    for k in eachindex(Xbl) 
        z[k, :] = rd(vXbl[k], object.fitm.T, object.weights) 
    end
    rdxbl2t = DataFrame(z, nam)
    # Correlation between the X-variables and the global LVs 
    z = corm(X, object.fitm.T, object.weights)  
    corx2t = DataFrame(z, nam)      
    (explvarx = explvarx, rvxbl2t, rdxbl2t, corx2t)
end


