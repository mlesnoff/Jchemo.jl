"""
    rosaplsr(; kwargs...)
    rosaplsr(Xbl, Y; kwargs...)
    rosaplsr(Xbl::Vector{Matrix{Q}}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    rosaplsr!(Xbl::Vector{Matrix{Q}}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
Multiblock ROSA PLSR (Liland et al. 2016).
* `Xbl` : List of blocks (vector of matrices) of X-data. For instance, output of function `mblock` 
    from data (n, p).  
* `Y` : Y-data (n, q).
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`).
Keyword arguments:
* `nlv` : Nb. latent variables (LVs; = scores) to compute.
* `scalx` : Symbol, or a vector of symbols (of length equal to the number of blocks), defining
    the column scaling in each block (before the block scaling). Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD). If not a vector, the same value
    is applied to each block.
* `scaly` : Symbol defining the column scaling of `Y`. Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD).

The function has the following differences with the original algorithm of Liland et al. (2016):
* Scores T (latent variables LVs) are not normed to 1.
* Multivariate `Y` is allowed. In such a case, the squared residuals are summed over the columns to find the 
    winning block for each global LV (therefore, Y-columns should have the same scale).

# References
Liland, K.H., Næs, T., Indahl, U.G., 2016. ROSA — a fast extension of partial least squares regression 
for multiblock data analysis. Journal of Chemometrics 30, 651–662. https://doi.org/10.1002/cem.2824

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

nlv = 3
scalx = :none
#scalx = :std
model = rosaplsr(; nlv, scalx)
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
rosaplsr(; kwargs...) = JchemoModel(rosaplsr, nothing, kwargs)

function rosaplsr(Xbl, Y; kwargs...)
    Xbl = ensure_mat.(Xbl)
    Y = ensure_mat(Y)
    n = nro(Xbl[1])
    rosaplsr(Xbl, Y, pweight(ones(eltype(Xbl[1]), n)); kwargs...)
end

function rosaplsr(Xbl::Vector{Matrix{Q}}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    nbl = length(Xbl)  
    vXbl = list(Matrix{Q}, nbl)
    @inbounds for k in eachindex(Xbl)
        vXbl[k] = copy(Xbl[k])
    end
    rosaplsr!(vXbl, copy(ensure_mat(Y)), weights; kwargs...)
end

function rosaplsr!(Xbl::Vector{Matrix{Q}}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    par = recovkw(ParRosaplsr, kwargs).par  
    n, q = size(Y)
    nbl = length(Xbl)
    pbl = nco.(Xbl) ; ptot = sum(pbl)
    nlv = min(n, ptot, par.nlv) # to do: consider if ptot should not be replaced by pmin = minimum(pbl)
    par.nlv = nlv
    sqrtw = sqrt.(weights.values)
    # Xbl: column centering and scaling
    fitm_bl = blockscal(Xbl, weights; centrx = :mean, scalx = par.scalx, bscal = :none)
    transf!(fitm_bl, Xbl)
    # Y: centering and scaling
    csy = cscale(Y, weights; centrx = :mean, scalx = par.scaly)
    transf!(csy, Y)
    # Pre-allocation
    W  = similar(Xbl[1], ptot, nlv)
    V  = similar(W)
    T  = similar(Xbl[1], n, nlv)
    TT = similar(Xbl[1], nlv)    
    C  = similar(Xbl[1], q, nlv)
    DY = similar(Xbl[1], n, q)
    t  = similar(Xbl[1], n)
    dt = similar(t)   
    c  = similar(Xbl[1], q)
    vbl = list(AbstractVector{Q}, nbl)
    v  = similar(Xbl[1], ptot)
    corr = similar(Xbl[1], nbl)
    Wbl = list(Array{Q}, nbl)
    wbl = list(AbstractVector{Q}, nbl)      # List of the weights "w" by block for a given "a"
    zT = similar(Xbl[1], n, nbl)    # Matrix gathering the nbl scores for a given "a"
    bl = fill(zero(Int), nlv)
    # Old
    #ssr = similar(Xbl[1], nbl)
    #Res = zeros(n, q, nbl)
    # Start 
    @inbounds for a = 1:nlv
        DY .= fweightr(Y, weights.values)  # apply the metric to the covariance
        @inbounds for k in eachindex(Xbl)
            XtY = Xbl[k]' * DY
            if q == 1
                wbl[k] = vec(XtY)
                #wbl[k] = vec(Statistics.cor(Xbl[k], Y))
                wbl[k] ./= normv(wbl[k])
            else
                wbl[k] = svd!(XtY).U[:, 1]
            end
            zT[:, k] .= Xbl[k] * wbl[k]
        end
        # GS Orthogonalization of the scores
        if a > 1
            z = vcol(T, 1:(a - 1))
            zw = fweightr(z, sqrtw)
            zTw = fweightr(zT, sqrtw)
            b = zw \ zTw
            zT .= zT .- z * b
        end
        # Selection of the winner block (opt)
        @inbounds for k in eachindex(Xbl)
            t = vcol(zT, k)
            corr[k] = sum(corm(Y, t, weights).^2)
        end
        opt = argmax(corr)
        # Faster than:
        # Old
        #@inbounds for k in eachindex(Xbl)
        #    t = vcol(zT, k)
        #    @. dt = weights.values * t
        #    tt = dot(t, dt)
        #    Res[:, :, k] .= Y .- (t * t') * DY / tt
        #end
        #ssr = vec(sum(Res.^2, dims = (1, 2)))
        #opt = findmin(ssr)[2][1]
        # End
        bl[a] = opt
        # Outputs for winner block
        t .= zT[:, opt]
        @. dt = weights.values * t
        tt = dot(t, dt)
        mul!(c, Y', dt)
        c ./= tt     
        T[:, a] .= t
        TT[a] = tt
        C[:, a] .= c
        # Old
        #Y .= Res[:, :, opt]
        # End
        Y .-= (t * t') * DY / tt
        for k in eachindex(Xbl)
            vbl[k] = Xbl[k]' * dt
        end
        v .= reduce(vcat, vbl)
        @. V[:, a] = v / tt
        # Orthogonalization of the weights "w" by block
        zw = wbl[opt]
        if (a > 1) && isassigned(Wbl, opt)       
            zW = Wbl[opt]
            zw .= zw .- zW * (zW' * zw)
        end
        zw ./= normv(zw)
        if !isassigned(Wbl, opt) 
            Wbl[opt] = reshape(zw, :, 1)
        else
            Wbl[opt] = hcat(Wbl[opt], zw)
        end
        # Build the weights over the overall matrix
        z = zeros(Q, nbl)
        z[opt] = 1
        W[:, a] .= reduce(vcat, z .* wbl)
    end
    R = W / (V' * W)
    Rosaplsr(T, V, R, W, C, TT, bl, fitm_bl, csy, weights, par)
end

""" 
    transf(object::Rosaplsr, Xbl)
    transf(object::Rosaplsr, Xbl, nlv::Int)
Compute latent variables (LVs; = scores) from a fitted model.
* `object` : The fitted model.
* `Xbl` : A list of blocks (vector of matrices) 
    of X-data for which LVs are computed.
* `nlv` : Nb. LVs to compute.
""" 
function transf(object::Rosaplsr, Xbl)
    vXbl = transf(object.fitm_bl, Xbl)
    fconcat(vXbl) * object.R
end

function transf(object::Rosaplsr, Xbl, nlv::Int)
    nlv = min(nlv, object.par.nlv)
    vXbl = transf(object.fitm_bl, Xbl)
    fconcat(vXbl) * vcol(object.R, 1:nlv)
end

"""
    coef(object::Rosaplsr)
    coef(object::Rosaplsr, nlv::Int)
Compute the b-coefficients of a model fitted with `nlv` LVs.
* `object` : The fitted model.
* `nlv` : Nb. LVs to consider.
""" 
coef(object::Rosaplsr) = coef(object, object.par.nlv)

function coef(object::Rosaplsr, nlv::Int)
    nlv = min(nlv, object.par.nlv)
    nbl = length(object.fitm_bl.csx)
    xcenters = reduce(vcat, [object.fitm_bl.csx[k].centers for k = 1:nbl])
    xscales = reduce(vcat, [object.fitm_bl.csx[k].scales for k = 1:nbl])
    theta = vcol(object.C, 1:nlv)'  # coefs regression of Y on T
    Dy = Diagonal(object.csy.scales)
    B = fweightr(vcol(object.R, 1:nlv), 1 ./ xscales) * theta * Dy
    int = object.csy.centers' .- xcenters' * B
    (B = B, int, nlv)
end

"""
    predict(object::Rosaplsr, Xbl)
    predict(object::Rosaplsr, Xbl, nlv::Union{Int, AbstractVector{Int}})
Compute Y-predictions from a fitted model.
* `object` : The fitted model.
* `Xbl` : A list of blocks (vector of matrices) of X-data for which predictions are computed.
* `nlv` : Nb. LVs, or collection of nb. LVs, to consider. 
""" 
predict(object::Rosaplsr, Xbl) = predict(object, Xbl, object.par.nlv)

function predict(object::Rosaplsr,  Xbl, nlv::Union{Int, AbstractVector{Int}})
    a = object.par.nlv
    if isa(nlv, Int)
        nlv = min(nlv, a)
    else
        nlv = min(minimum(nlv), a):min(maximum(nlv), a)
    end
    le_nlv = length(nlv)
    Q = eltype(Xbl[1][1, 1])
    X = fconcat(Xbl)
    pred = list(Matrix{Q}, le_nlv)
    @inbounds for i in eachindex(nlv)
        z = coef(object, nlv[i])
        pred[i] = z.int .+ X * z.B
    end 
    if le_nlv == 1 ; pred = pred[1] ; end
    (pred = pred,)
end

