"""
    plsnipals(; kwargs...)
    plsnipals(X, Y; kwargs...)
    plsnipals(X::AbstractMatrix{Q}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
    plsnipals!(X::AbstractMatrix{Q}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
Partial Least Squares Regression (PLSR) with the Nipals algorithm.
* `X` : X-data (n, p).
* `Y` : Y-data (n, q).
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`).
Keyword arguments:
* `nlv` : Nb. latent variables (LVs) to compute.
* `scalx` : Symbol defining the column scaling of `X`. Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD).
* `scaly` : Same as `scalx` for `Y`.

In this function, for PLS2 (multivariate Y), the Nipals iterations are replaced by a direct computation of the 
PLS weights (w) by SVD decomposition of matrix X'Y (Hoskuldsson 1988 p.213).

See function `plskern` for examples.

# References
Hoskuldsson, A., 1988. PLS regression methods. Journal of Chemometrics 2, 211-228.
https://doi.org/10.1002/cem.1180020306

Tenenhaus, M., 1998. La régression PLS: thÃ©orie et pratique. Editions Technip, Paris, France.

Wold, S., Sjostrom, M., Eriksson, l., 2001. PLS-regression: a basic tool for chemometrics. 
Chem. Int. Lab. Syst., 58, 109-130.
""" 
plsnipals(; kwargs...) = JchemoModel(plsnipals, nothing, kwargs)

function plsnipals(X, Y; kwargs...)
    X = ensure_mat(X)
    Y = ensure_mat(Y)
    weights = pweight(ones(eltype(X), nro(X)))
    plsnipals(X, Y, weights; kwargs...)
end

function plsnipals(X::AbstractMatrix{Q}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
    plsnipals!(copy(X), copy(Y), weights; kwargs...)
end

function plsnipals!(X::AbstractMatrix{Q}, Y::AbstractMatrix{Q}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
    par = recovkw(ParPlsr, kwargs).par
    n, p = size(X)
    q = nco(Y)
    nlv = min(n, p, par.nlv)
    par.nlv = nlv
    # Centering and scaling
    csx = cscale(X, weights; centrx = :mean, scalx = par.scalx)
    transf!(csx, X)
    csy = cscale(Y, weights; centrx = :mean, scalx = par.scaly)
    transf!(csy, Y)
    # XtY = X' * (D * Y) : computed once, then deflated by rank-one updates
    XtY = X' * fweightr(Y, weights.values)
    # Pre-allocation
    T  = similar(X, n, nlv)
    W  = similar(X, p, nlv)
    V  = similar(W)
    C  = similar(X, q, nlv)
    TT = similar(X, nlv)
    t  = similar(X, n)
    dt = similar(t)   
    w  = similar(X, p)
    v  = similar(w)
    c  = similar(X, q)
    tmpXtY = similar(XtY)   # protects XtY from 'svd!'   
    # End
    @inbounds for a = 1:nlv
        if q == 1
            w .= vec(XtY)
            w ./= normv(w)
        else
            w .= svd!(copyto!(tmpXtY, XtY)).U[:, 1]
        end
        mul!(t, X, w)
        @. dt = weights.values * t
        tt = dot(t, dt)
        mul!(v, X', dt)
        v ./= tt
        mul!(c, Y', dt)
        c ./= tt                      
        # Deflation with respect to t (asymetric PLS), e.g. X = X - t * v'
        # Use of 5-arg mul!: mul!(C, A, B, α, β) ==> C = C β + A B α 
        mul!(XtY, v, c', -tt, one(Q))
        mul!(X,   t, v', -one(Q), one(Q))
        mul!(Y,   t, c', -one(Q), one(Q))
        # More costly alternative:
        #mul!(tmpXtY, v, c')
        #@. XtY -= tt * tmpXtY
        #mul!(tmpX, t, v')
        #X .-= tmpX
        #mul!(tmpY, t, c')
        #Y .-= tmpY
        # End
        V[:, a] .= v  
        T[:, a] .= t
        W[:, a] .= w
        C[:, a] .= c
        TT[a] = tt
    end
    R = W / (V' * W)
    Plsr(T, V, R, W, C, TT, csx, csy, weights, par)
end

