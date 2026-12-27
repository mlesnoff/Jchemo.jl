"""
    kplsr(; kwargs...)
    kplsr(X, Y; kwargs...)
    kplsr(X::AbstractMatrix{Q}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
    kplsr!(X::AbstractMatrix{Q}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
Kernel partial least squares regression (KPLSR) implemented with a Nipals algorithm (Rosipal & Trejo, 2001).
* `X` : X-data (n, p).
* `Y` : Y-data (n, q).
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`).
Keyword arguments:
* `nlv` : Nb. latent variables (LVs) to consider. 
* `kern` : Type of kernel used to compute the Gram matrices. Possible values are `:rbf` (default), and `:pol`. 
    See functions `krbf` and `kpol`, respectively, for their keyword arguments.
* `scalx` : Symbol defining the column scaling of `X`. Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD).
* `scaly` : Same as `scalx` for `Y`.

This algorithm becomes slow for n > 1000. Use function `dkplsr` instead.

# References 
Rosipal, R., Trejo, L.J., 2001. Kernel Partial Least Squares Regression in Reproducing Kernel Hilbert Space. 
Journal of Machine Learning Research 2, 97-123.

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

nlv = 20
kern = :rbf ; gamma = 1e-1
model = kplsr(; nlv, kern, gamma) ;
fit!(model, Xtrain, ytrain)
@names model
@names model.fitm
@head model.fitm.T

coef(model)
coef(model, 3)

@head transf(model, Xtest)
@head transf(model, Xtest, 3)

res = predict(model, Xtest)
@head res.pred
@show rmsep(res.pred, ytest)
plotxy(res.pred, ytest; color = (:red, .5), bisect = true, xlabel = "Prediction", 
    ylabel = "Observed").f    

####### Example of fitting the function sinc(x) described in Rosipal & Trejo 2001 p. 105-106 
 
x = collect(-10:.2:10) 
x[x .== 0] .= 1e-5
n = length(x)
zy = sin.(abs.(x)) ./ abs.(x) 
y = zy + .2 * randn(n) 
nlv = 2
kern = :rbf ; gamma = 1 / 3
model = kplsr(; nlv, kern, gamma) 
fit!(model, x, y)
pred = predict(model, x).pred 
f, ax = scatter(x, y) 
lines!(ax, x, zy, label = "True model")
lines!(ax, x, vec(pred), label = "Fitted model")
axislegend("Method")
f
```
""" 
kplsr(; kwargs...) = JchemoModel(kplsr, nothing, kwargs)

function kplsr(X, Y; kwargs...)
    X = ensure_mat(X)
    Y = ensure_mat(Y)
    weights = pweight(ones(eltype(X), nro(X)))
    kplsr(X, Y, weights; kwargs...)
end

function kplsr(X::AbstractMatrix{Q}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
    kplsr!(copy(X), copy(Y), weights; kwargs...)
end

function kplsr!(X::AbstractMatrix{Q}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
    par = Jchemo.recovkw(ParKplsr{Q}, kwargs).par
    @assert in([:rbf ; :pol])(par.kern) "Wrong value for argument 'kern'."
    n = nro(X)
    q = nco(Y)
    nlv = par.nlv
    # Centering Y and scaling X, Y
    # No need to center X (what is centered is the kernel)
    csx = cscale(X, weights; centrx = :none, scalx = par.scalx)
    transf!(csx, X)
    csy = cscale(Y, weights; centrx = :mean, scalx = par.scaly)
    transf!(csy, Y)
    # End    
    fkern = par.kern === :rbf ? krbf : kpol
    K = fkern(X, X; kwargs...)
    Kt = K'    
    DKt = fweightr(Kt, weights.values)
    vtot = sum(DKt; dims = 1)  # keep matrix format
    Kc = K .- vtot' .- vtot .+ sum(fweightr(DKt', weights.values)) 
    I = Diagonal(ones(Q, n))
    # Pre-allocation
    T = similar(X, n, nlv)
    U = similar(T)
    C = similar(X, q, nlv)
    iter = zeros(Int, nlv)
    t  = similar(X, n)
    dt = similar(t)
    c  = similar(X, q)
    u  = similar(t)
    zu = similar(t)
    aK = similar(t)
    bK = similar(t)
    u = similar(t)
    # End
    K .= Kc  # initialization
    for a in 1:nlv
        if q == 1      
            mul!(t, K, vec(fweightr(Y, weights.values)))  # t = K * D * Y         
            t ./= sqrt(dot(t, weights.values .* t))
            @. dt = weights.values * t
            mul!(c, Y', dt)
            mul!(u, Y, c)
            u ./= normv(u) 
        else
            u .= Y[:, 1]
            ztol = Q(1.)
            ziter = 1
            while ztol > par.tol && ziter <= par.maxit
                mul!(t, K, weights.values .* u)
                t ./= normv(t, weights) 
                @. dt = weights.values * t                
                mul!(c, Y', dt)
                zu .= Y * c 
                zu ./= normv(zu) 
                ztol = sqrt(sum((u - zu).^2))
                u .= zu
                ziter = ziter + 1
            end
            iter[a] = ziter - 1
        end
        # Slow:
        #z = I - t * dt'  
        #K .= z * K * z'  
        # More efficient:
        mul!(aK, K', dt)   # aK' = dt' * K
        mul!(bK, K, dt)
        s = dot(dt, bK)
        mul!(K, t, aK', -one(Q), one(Q))
        mul!(K, bK, t', -one(Q), one(Q))
        mul!(K, t, t', s, one(Q))
        # End
        mul!(Y, t, c', -one(Q), one(Q))
        T[:, a] .= t
        C[:, a] .= c
        U[:, a] .= u
    end
    DU = fweightr(U, weights.values)
    zR = DU / (T' * fweightr(Kc, weights.values) * DU)   # = DU / (T' * D * Kc * DU)
    Kplsr(X, Kt, T, C, U, zR, DKt, vtot, csx, csy, weights, iter, kwargs, par) 
end

""" 
    transf(object::Kplsr, X)
    transf(object::Kplsr, X, nlv::Int)
Compute latent variables (LVs; = scores) from a fitted model.
* `object` : The fitted model.
* `X` : X-data for which LVs are computed.
* `nlv` : Nb. LVs to consider.
""" 
transf(object::Kplsr, X) = transf(object, X, object.par.nlv)

function transf(object::Kplsr, X, nlv::Int)
    nlv = min(nlv, object.par.nlv)
    fkern = object.par.kern === :rbf ? krbf : kpol
    K = fkern(fscale(X, object.csx.scales), object.X; object.kwargs...)
    DKt = fweightr(K', object.weights.values) 
    vtot = sum(DKt; dims = 1)  # keep matrix format
    Kc = K .- vtot' .- object.vtot .+ sum(fweightr(object.DKt', object.weights.values))  
    Kc * vcol(object.R, 1:nlv)
end

"""
    coef(object::Kplsr)
    coef(object::Kplsr, nlv::Int)
Compute the coefficients of a fitted model.
* `object` : The fitted model.
* `nlv` : Nb. LVs to consider. 
   
""" 
coef(object::Kplsr) = coef(object::Kplsr, object.par.nlv)

function coef(object::Kplsr, nlv::Int)
    nlv = min(nlv, object.par.nlv)
    beta = vcol(object.C, 1:nlv)'
    q = length(object.csy.centers)
    int = reshape(object.csy.centers, 1, q)
    (beta = beta, int, nlv)
end

"""
    predict(object::Kplsr, X)
    predict(object::Kplsr, X, nlv::Union{Int, AbstractVector{Int}})
Compute Y-predictions from a fitted model.
* `object` : The fitted model.
* `X` : X-data for which predictions are computed.
* `nlv` : Nb. LVs, or collection of nb. LVs, to consider. 
If nothing, it is the maximum nb. LVs.
""" 
function predict(object::Kplsr, X)
    T = transf(object, X)
    coefs = coef(object)
    pred = coefs.int .+ T * coefs.beta * Diagonal(object.csy.scales)
    (pred = pred, nlv = object.par.nlv)
end

function predict(object::Kplsr, X, nlv::Union{Int, AbstractVector{Int}})
    X = ensure_mat(X)
    Q = eltype(X)
    a = object.par.nlv
    if isa(nlv, Int)
        nlv = min(nlv, a)
    else
        nlv = min(minimum(nlv), a):min(maximum(nlv), a)
    end
    le_nlv = length(nlv)
    T = transf(object, X)
    pred = list(Matrix{Q}, le_nlv)
    @inbounds for i in eachindex(nlv)
        coefs = coef(object, nlv[i])
        pred[i] = coefs.int .+ vcol(T, 1:nlv[i]) * coefs.beta * Diagonal(object.csy.scales)
    end 
    (pred = pred, nlv)
end
