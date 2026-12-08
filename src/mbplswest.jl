"""
    mbplswest(; kwargs...)
    mbplswest(Xbl, Y; kwargs...)
    mbplswest(Xbl::Vector{AbstractMatrix{Q}}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    mbplswest!(Xbl::Vector{AbstractMatrix{Q}}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
Multiblock PLSR (MBPLSR) - Nipals algorithm.
* `Xbl` : List of blocks (vector of matrices) of X-data. For instance, output of function `mblock` from data (n, p).  
* `Y` : Y-data (n, q).
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`).
Keyword arguments:
* `nlv` : Nb. global latent variables (LVs; = scores) to compute.
* `tol` : Tolerance value for convergence (Nipals).
* `maxit` : Maximum number of iterations (Nipals).
* `scalx` : Symbol, or a vector of symbols (of length equal to the number of blocks), defining
    the column scaling in each block (before the block scaling). Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD). If not a vector, the same value
    is applied to each block.
* `scaly` : Symbol defining the column scaling of `Y`. Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD).
* `bscal` : Type of block scaling. See function `blockscal` for possible values.
    The block scales are computed after the column centering, and eventual scaling, in each block.

This functions implements the MBPLSR Nipals algorithm such as in Westerhuis et al. 1998. The function gives the same 
global scores and predictions as function `mbplsr`.

Function `summary` returns: 
* `explvarx` : Proportion of the total X inertia (squared Frobenious norm) explained by the global LVs.
* `rvxbl2t` : RV coefficients between each block and the global LVs.
* `rdxbl2t` : Rd coefficients between each block (= Xbl[k]) and the global LVs.
* `cortbl2t` : Correlations between the block LVs (= Tbl[k]) and the global LVs.
* `corx2t` : Correlation between the X-variables and the global LVs.  

# References 
Westerhuis, J.A., Kourti, T., MacGregor, J.F., 1998. Analysis of multiblock and hierarchical PCA and PLS models. 
Journal of Chemometrics 12, 301–321. 
https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5<301::AID-CEM515>3.0.CO;2-S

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
model = mbplswest(; nlv, bscal)
fit!(model, Xbltrain, ytrain)
@names model 
@names fitm = model.fitm  

@head transf(model, Xbltrain)
@head fitm.T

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
```
"""
mbplswest(; kwargs...) = JchemoModel(mbplswest, nothing, kwargs)

function mbplswest(Xbl, Y; kwargs...)
    Xbl = ensure_mat.(Xbl)
    Y = ensure_mat(Y)
    n = nro(Xbl[1])
    mbplswest(Xbl, Y, pweight(ones(eltype(Xbl[1]), n)); kwargs...)
end

function mbplswest(Xbl::Vector{AbstractMatrix{Q}}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    nbl = length(Xbl)  
    vXbl = list(Matrix{Q}, nbl)
    @inbounds for k in eachindex(Xbl)
        vXbl[k] = copy(Xbl[k])
    end
    mbplswest!(vXbl, copy(ensure_mat(Y)), weights; kwargs...)
end

function mbplswest!(Xbl::Vector{AbstractMatrix{Q}}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    par = recovkw(ParMbplsr{Q}, kwargs).par
    @assert in([:none, :frob])(par.bscal) "Wrong value for argument 'bscal'."
    n, q = size(Y)
    nbl = length(Xbl)
    pbl = nco.(Xbl) ; ptot = sum(pbl)
    nlv = min(n, ptot, par.nlv) # to do: consider if ptot should not be replaced by pmin = minimum(pbl)
    par.nlv = nlv
    # Xbl: column centering and scaling, and block scaling
    fitm_bl = blockscal(Xbl, weights; centrx = :mean, scalx = par.scalx, bscal = par.bscal)
    transf!(fitm_bl, Xbl)
    # Y: centering and scaling
    csy = cscale(Y, weights; centrx = :mean, scalx = par.scaly)
    transf!(csy, Y)
    # Row metric
    sqrtw = sqrt.(weights.values)
    invsqrtw = 1 ./ sqrtw
    @inbounds for k in eachindex(Xbl) 
        fweightr!(Xbl[k], sqrtw)
    end
    fweightr!(Y, sqrtw)
    # Pre-allocation
    X = similar(Xbl[1], n, ptot)
    Tbl = list(Matrix{Q}, nbl)
    for k in eachindex(Xbl) ; Tbl[k] = similar(Xbl[1], n, nlv) ; end
    Tb = list(Matrix{Q}, nlv)
    for a = 1:nlv ; Tb[a] = similar(Xbl[1], n, nbl) ; end
    Vbl = list(Matrix{Q}, nbl)
    for k in eachindex(Xbl) ; Vbl[k] = similar(Xbl[1], pbl[k], nlv) ; end
    Tx = similar(Xbl[1], n, nlv)
    Wx = similar(Xbl[1], ptot, nlv)
    Wytild = similar(Xbl[1], q, nlv)
    Vx = similar(Wx)
    tk  = similar(Xbl[1], n)
    tx = similar(tk)
    ty  = similar(tk)
    wx = similar(Xbl[1], ptot)
    vx = similar(wx)
    wy  = similar(Xbl[1], q)
    wytild = similar(wy)
    TTx = similar(Xbl[1], nlv)
    niter = zeros(Int, nlv)
    # End
    @inbounds for a = 1:nlv
        ty = Y[:, 1]
        cont = true
        iter = 1
        while cont
            t0 = copy(ty)
            for k in eachindex(Xbl)
                wktild = Xbl[k]' * ty / dot(ty, ty)
                dk = normv(wktild)
                wk = wktild / dk
                tk = Xbl[k] * wk
                vk =  Xbl[k]' * tk
                vk ./= dot(tk, tk)
                Vbl[k][:, a] .= vk
                Tb[a][:, k] .= tk
                Tbl[k][:, a] .= invsqrtw .* tk  
            end
            w = Tb[a]' * ty / dot(ty, ty) 
            w ./= normv(w)
            tx .= Tb[a] * w
            wy .= Y' * tx
            wy ./= normv(wy)
            ty .= Y * wy
            dif = sum((ty .- t0).^2)
            iter = iter + 1
            if (dif < par.tol) || (iter > par.maxit)
                cont = false
            end
        end
        niter[a] = iter - 1
        # For global
        ttx = dot(tx, tx)
        X .= fconcat(Xbl)
        wx .= X' * ty / dot(ty, ty)    
        wx ./= normv(wx)
        mul!(vx, X', tx)
        vx ./= ttx
        wytild .= Y' * tx / ttx
        # End           
        Tx[:, a] .= tx   
        Wx[:, a] .= wx
        Vx[:, a] .= vx
        Wytild[:, a] .= wytild
        TTx[a] = ttx
        @inbounds for k in eachindex(Xbl)
            Xbl[k] .-= tx * tx' * Xbl[k] / ttx
        end
        Y .-= tx * wytild'
    end
    fweightr!(Tx, invsqrtw)
    Rx = Wx * inv(Vx' * Wx)
    lb = nothing
    Mbplswest(Tx, Vx, Rx, Wx, Wytild, Tb, Tbl, Vbl, TTx, fitm_bl, csy, weights, 
        lb, niter, par)
end

""" 
    transf(object::Mbplswest, Xbl)
    transf(object::Mbplswest, Xbl, nlv::Int)
Compute latent variables (LVs; = scores) from a fitted model.
* `object` : The fitted model.
* `Xbl` : A list of blocks (vector of matrices) of X-data for which LVs are computed.
* `nlv` : Nb. LVs to compute.
""" 
function transf(object::Mbplswest, Xbl)
    vXbl = transf(object.fitm_bl, Xbl)    
    fconcat(vXbl) * object.R 
end

function transf(object::Mbplswest, Xbl, nlv::Int)
    nlv = min(nlv, object.par.nlv)
    vXbl = transf(object.fitm_bl, Xbl)    
    fconcat(vXbl) * vcol(object.R, 1:nlv) 
end

"""
    predict(object::Mbplswest, Xbl)
    predict(object::Mbplswest, Xbl, nlv::Union{Int, AbstractVector{Int}})
Compute Y-predictions from a fitted model.
* `object` : The fitted model.
* `Xbl` : A list of blocks (vector of matrices) of X-data for which predictions are computed.
* `nlv` : Nb. LVs, or collection of nb. LVs, to consider. 
""" 
predict(object::Mbplswest, Xbl) = predict(object, Xbl, object.par.nlv)

function predict(object::Mbplswest, Xbl, nlv::Union{Int, AbstractVector{Int}})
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
    @inbounds  for i = 1:le_nlv
        znlv = nlv[i]
        W = Diagonal(object.csy.scales)
        beta = vcol(object.C, 1:znlv)'
        int = object.csy.centers'
        pred[i] = int .+ vcol(T, 1:znlv) * beta * W 
    end 
    if le_nlv == 1 ; pred = pred[1] ; end
    (pred = pred, nlv)
end

"""
    summary(object::Mbplswest, Xbl)
Summarize the fitted model.
* `object` : The fitted model.
* `Xbl` : The X-data that was used to 
    fit the model.
""" 
function Base.summary(object::Mbplswest, Xbl)
    Q = eltype(Xbl[1][1, 1])
    n, nlv = size(object.T)
    nbl = length(Xbl)
    # Column centering and scaling, and block scaling
    vXbl = transf(object.fitm_bl, Xbl)
    X = fconcat(vXbl)
    # Proportion of the total X-inertia explained by each global LV
    ssk = zeros(Q, nbl)
    @inbounds for k in eachindex(Xbl)
        ssk[k] = frob2(vXbl[k], object.weights)
    end
    tt = object.TT
    tt_adj = (colnorm(object.V).^2) .* tt  # tt_adj[a] = p[a]'p[a] * tt[a]
    pvar = tt_adj / sum(ssk)
    cumpvar = cumsum(pvar)
    xvar = tt_adj / n    
    explvarx = DataFrame(nlv = collect(1:nlv), var = xvar, pvar = pvar, cumpvar = cumpvar)
    # RV between each Xk and the global LVs
    nam = string.("lv", 1:nlv)
    z = zeros(Q, nbl, nlv)
    for k in eachindex(Xbl), a = 1:nlv
        z[k, a] = rv(vXbl[k], object.T[:, a], object.weights) 
    end
    rvxbl2t = DataFrame(z, nam)
    # Rd between each Xk and the global LVs
    z = zeros(Q, nbl, nlv)
    for k in eachindex(Xbl) 
        z[k, :] = rd(vXbl[k], object.T, object.weights) 
    end
    rdxbl2t = DataFrame(z, nam)
    # Correlation between the block LVs and the global LVs
    z = zeros(Q, nbl, nlv)
    for k in eachindex(Xbl), a = 1:nlv 
        z[k, a] = corv(object.Tbl[k][:, a], object.T[:, a], object.weights) 
    end
    cortbl2t = DataFrame(z, nam)
    # Correlation between the X-variables and the global LVs 
    z = corm(X, object.T, object.weights)  
    corx2t = DataFrame(z, nam)  
    (explvarx = explvarx, rvxbl2t, rdxbl2t, cortbl2t, corx2t)
end
