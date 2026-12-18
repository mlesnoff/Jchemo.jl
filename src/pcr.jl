"""
    pcr(; kwargs...)
    pcr(X, Y; kwargs...)
    pcr(X::AbstractMatrix{Q}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
    pcr!(X::AbstractMatrix{Q}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
Principal component regression (PCR) with a SVD factorization.
* `X` : X-data (n, p).
* `Y` : Y-data (n, q).
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`).
Keyword arguments:
* `nlv` : Nb. of principal components (PCs).
* `scalx` : Symbol defining the column scaling of `X`. Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD).

# Examples
```julia
using Jchemo, JchemoData, JLD2, CairoMakie
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/cassav.jld2") 
@load db dat
@names dat
X = dat.X 
y = dat.Y.tbc
year = dat.Y.year
tab(year)
s = year .<= 2012
Xtrain = X[s, :]
ytrain = y[s]
Xtest = rmrow(X, s)
ytest = rmrow(y, s)

nlv = 15
model = pcr(; nlv) ;
fit!(model, Xtrain, ytrain)
@names model
@names fitm = model.fitm 
@names fitm
typeof(fitm.fitm)
@names fitm.fitm

@head transf(model, Xtrain)
@head fitm.fitm.T

@head transf(model, Xtest)
@head transf(model, Xtest, 3)

coef(model)
coef(model, 3)

res = predict(model, Xtest)
@head res.pred
@show rmsep(res.pred, ytest)
plotxy(res.pred, ytest; color = (:red, .5), bisect = true, xlabel = "Prediction", 
    ylabel = "Observed").f    

res = predict(model, Xtest, 1:2)
@head res.pred[1]
@head res.pred[2]

res = summary(model, Xtrain) ;
@names res
z = res.explvarx
plotgrid(z.nlv, z.cumpvar; step = 2, xlabel = "Nb. LVs", ylabel = "Prop. Explained X-Variance").f
```
""" 
pcr(; kwargs...) = JchemoModel(pcr, nothing, kwargs)

function pcr(X, Y; kwargs...)
    X = ensure_mat(X)
    Y = ensure_mat(Y)
    weights = pweight(ones(eltype(X), nro(X)))
    pcr(X, Y, weights; kwargs...)
end

function pcr(X::AbstractMatrix{Q}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
    pcr!(copy(X), copy(Y), weights; kwargs...)
end

function pcr!(X::AbstractMatrix{Q}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
    par = recovkw(ParPcr, kwargs).par
    # Y centering (No need to scale Y)
    # X is centered and scale in pcasvd
    csy = cscale(Y, weights; centrx = :mean, scalx = :none)
    transf!(csy, Y)
    # End
    fitm = pcasvd!(X, weights; nlv = par.nlv, scalx = par.scalx)
    par.nlv = fitm.par.nlv
    # Below, first term of the product is equal to Diagonal(1 ./ fitm.sv[1:nlv].^2) 
    # if T is D-orthogonal. This is the case for the actual version (pcasvd)
    # theta: coefs regression of Y on T (= C')
    # not needed (same theta): fcenter!(Y, ycenters)    
    sqrtw = sqrt.(fitm.weights.values)
    vT = fweightr(fitm.T, sqrtw)
    vY = fweightr(Y, sqrtw)
    theta = vT \ vY    
    Pcr(fitm, Matrix(theta'), csy, par) 
end

""" 
    transf(object::Union{Pcr, Spcr}, X)
    transf(object::Union{Pcr, Spcr}, X, nlv::Int)
Compute latent variables (LVs; = scores) from a fitted model and a matrix X.
* `object` : The fitted model.
* `X` : Matrix (m, p) for which LVs are computed.
* `nlv` : Nb. LVs to consider.
""" 
transf(object::Union{Pcr, Spcr}, X) = transf(object.fitm, X)

transf(object::Union{Pcr, Spcr}, X, nlv::Int) = transf(object.fitm, X, nlv)

"""
    coef(object::Pcr)
    coef(object::Pcr, nlv::Int)
Compute the b-coefficients of a LV-based model.
* `object` : The fitted model.
* `nlv` : Nb. LVs to consider.

For a model fitted from X (n, p) and Y (n, q), the returned objects are :
* `B` : A matrix (p, q) of the coefficients of the p variables. 
    If `nlv` = 0, `B` is a matrix of zeros. 
* `int` : A matrix (1, q) of the intercept coefficients.
""" 
function coef(object::Pcr)
    theta = object.C'
    Dy = Diagonal(object.csy.scales)
    # Not used for Spcr (since R not computed; while for Pcr, R = V)
    B = fweightr(object.fitm.V, 1 ./ object.fitm.csx.scales) * theta * Dy
    # In 'int': No correction is needed, since ycenters, xcenters and B are in the original scale 
    int = object.csy.centers' .- object.fitm.csx.centers' * B
    # End
    (B = B, int, nlv = object.par.nlv)
end

function coef(object::Pcr, nlv::Int)
    a = object.par.nlv
    nlv = isnothing(nlv) ? a : min(nlv, a)
    theta = vcol(object.C, 1:nlv)'
    Dy = Diagonal(object.csy.scales)
    # Not used for Spcr (since R not computed; while for Pcr, R = V)
    B = fweightr(vcol(object.fitm.V, 1:nlv), 1 ./ object.fitm.csx.scales) * theta * Dy
    # In 'int': No correction is needed, since ycenters, xcenters and B are in the original scale 
    int = object.csy.centers' .- object.fitm.csx.centers' * B
    # End
    (B = B, int, nlv)
end

"""
    summary(object::Union{Pcr, Spcr}, X)
Summarize the fitted model.
* `object` : The fitted model.
* `X` : The X-data that was used to fit the model.
""" 
function Base.summary(object::Union{Pcr, Spcr}, X)
    summary(object.fitm, X)
end




