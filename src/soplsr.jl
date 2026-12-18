"""
    soplsr(; kwargs...)
    soplsr(Xbl, Y; kwargs...)
    soplsr(Xbl::Vector{Matrix{Q}}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    soplsr!(Xbl::Vector{Matrix{Q}}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
Multiblock sequentially orthogonalized PLSR (SO-PLSR).
* `Xbl` : List of blocks (vector of matrices) of X-data For instance, output of function `mblock` from data (n, p).  
* `Y` : Y-data (n, q).
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`).
Keyword arguments:
* `nlv` : Nb. latent variables (LVs; = scores) to compute. Can be a single integer (same nb. LVs for each block) 
    or a vector of integers (nb. LVs for each block).
* `scalx` : Symbol, or a vector of symbols (of length equal to the number of blocks), defining
    the column scaling in each block (before the block scaling). Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD). If not a vector, the same value
    is applied to each block.
* `scaly` : Symbol defining the column scaling of `Y`. Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD).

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
Xbltest = mblock(rmrow(X, s), listbl)
ytrain = y[s]
ytest = rmrow(y, s) 
ntrain = nro(ytrain) 
ntest = nro(ytest) 
ntot = ntrain + ntest 
(ntot = ntot, ntrain , ntest)

nlv = 1
#nlv = [2, 1, 2]
#nlv = [2, 0, 1]
scalx = :none
#scalx = std
model = soplsr(; nlv, scalx)
fit!(model, Xbltrain, ytrain)
@names model 
@names model.fitm
@head model.fitm.T
@head transf(model, Xbltrain)
transf(model, Xbltest)

res = predict(model, Xbltest)
res.pred 
rmsep(res.pred, ytest)
```
"""
soplsr(; kwargs...) = JchemoModel(soplsr, nothing, kwargs)

function soplsr(Xbl, Y; kwargs...)
    Xbl = ensure_mat.(Xbl)
    Y = ensure_mat(Y)
    n = nro(Xbl[1])
    soplsr(Xbl, Y, pweight(ones(eltype(Xbl[1]), n)); kwargs...)
end

function soplsr(Xbl::Vector{Matrix{Q}}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    nbl = length(Xbl)  
    vXbl = list(Matrix{Q}, nbl)
    @inbounds for k in eachindex(Xbl)
        vXbl[k] = copy(Xbl[k])
    end
    soplsr!(vXbl, copy(ensure_mat(Y)), weights; kwargs...)
end

function soplsr!(Xbl::Vector{Matrix{Q}}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    par = recovkw(ParSoplsr, kwargs).par
    n, q = size(Y)   
    nbl = length(Xbl)
    pbl = nco.(Xbl)
    if length(par.nlv) == 1
        pmin = minimum(pbl)
        nlv = fill(min(n, pmin, par.nlv), nbl)
    else
        nlv = par.nlv
        @inbounds for k = 1:nbl
            nlv[k] = min(n, pbl[k], nlv[k])
        end
    end 
    par.nlv = nlv
    sqrtw = sqrt.(weights.values)
    # Xbl: column scaling
    fitm_bl = blockscal(Xbl, weights; centrx = :none, scalx = par.scalx, bscal = :none)
    transf!(fitm_bl, Xbl)
    # Y: scaling
    csy = cscale(Y, weights; centrx = :none, scalx = par.scaly)
    transf!(csy, Y)
    # End
    fitm = list(Jchemo.Plsr, nbl)
    fit = similar(Xbl[1], n, q)
    # Below, if 'scalx' = :std, object 'fit' is in scale 'scaled-Y' 
    # First block
    fitm[1] = plskern(Xbl[1], Y, weights; nlv = nlv[1], scalx = :none, scaly = :none)  
    T = fitm[1].T
    fit .= predict(fitm[1], Xbl[1]).pred
    # Other blocks
    b = list(Matrix{Q}, nbl) 
    if nbl > 1
        for i = 2:nbl
            vT = fweightr(T, sqrtw)
            vXbl = fweightr(Xbl[i], sqrtw) 
            b[i] = vT \ vXbl
            X = Xbl[i] - T * b[i]
            fitm[i] = plskern(X, Y - fit, weights; nlv = nlv[i], scalx = :none, scaly = :none)  
            T = hcat(T, fitm[i].T)
            fit .+= predict(fitm[i], X).pred 
        end
    end
    Soplsr(fitm, T, fit, b, fitm_bl, csy, par)
end

""" 
    transf(object::Soplsr, Xbl)
Compute latent variables (LVs; = scores) from a fitted model.
* `object` : The fitted model.
* `Xbl` : A list of blocks (vector of matrices) of X-data for which LVs are computed.
""" 
function transf(object::Soplsr, Xbl)
    nbl = length(Xbl)
    vXbl = transf(object.fitm_bl, Xbl)   
    T = transf(object.fitm[1], vXbl[1])
    if nbl > 1
        @inbounds for i = 2:nbl
            X = vXbl[i] - T * object.b[i]
            T = hcat(T, transf(object.fitm[i], X))
        end
    end
    T
end

"""
    predict(object::Soplsr, Xbl)
Compute Y-predictions from a fitted model.
* `object` : The fitted model.
* `Xbl` : A list of blocks (vector of matrices) of X-data for which predictions are computed.
""" 
function predict(object::Soplsr, Xbl)
    # A simpler and more direct way than below is to build a MLR(Y, T) in 'soplsr!', 
    # to store it in the output, and then to use predict(::Mlr, Tnew) 
    nbl = length(Xbl)
    vXbl = transf(object.fitm_bl, Xbl)   
    T = transf(object.fitm[1], vXbl[1])
    pred =  object.fitm[1].csy.centers' .+ T * object.fitm[1].C'
    if nbl > 1
        @inbounds for i = 2:nbl
            X = vXbl[i] - T * object.b[i]
            zT = transf(object.fitm[i], X)
            pred .+= object.fitm[i].csy.centers' .+ zT * object.fitm[i].C'
            T = hcat(T, transf(object.fitm[i], X))
        end
    end
    pred .= pred .* object.csy.scales' 
    (pred = pred,)
end

