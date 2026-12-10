struct Protoyclaplsprobda{Q<:Float}
    fitm::Vector{Plsprobda}    
    fitm_emb::Union{Nothing, Plsr}
    Xproto::Matrix{Q}
    ni::Vector{Int}
    lev::Vector{String}
    par::NamedTuple
end

# Not exported
function protoyclaplsqda(
        X::AbstractMatrix{Q}, y::AbstractVector{String}, ycla::AbstractVector{String}; 
        nlvdis::Int = 0, metric::Symbol = :eucl, 
        nlv::Int, alpha::Q = .0, 
        K::Int = 5, rep::Int = 1, 
        kavg::Int = 1, h::Q = 1., criw::Q = 4., squared::Bool = false, tolw::Q = 1e-4, 
        scalx::Symbol = :none
        ) where {Q<:Float}

    prior = :unif

    par = (nlvdis = nlvdis, metric, nlv, prior, alpha, K, kavg, h, criw, squared, tolw, scalx)

    taby = tab(ycla)
    lev = taby.lev         # clusters (each cluster = one prototype)
    ni = taby.n            # number of observations in each cluster
    nproto = length(lev)   # nb. prototypes (= nb. clusters in ycla)
    
    # For distances computations
    if par.nlvdis == 0
        fitm_emb = nothing
    else
        fitm_emb = plsrda(X, y; nlv = par.nlvdis, prior = par.prior, scalx = par.scalx).fitm_emb
    end

    # Prepare the fit and the storage of the nproto prototype models 
    fitm = list(Plsprobda, nproto)

    # Will store the prototype centers (in this version, = cluster centroids)
    Xproto = similar(X, nproto, nco(X))
    @inbounds for i in eachindex(lev)
    #Threads.@threads for i in eachindex(lev)
        ind = ycla .== lev[i]
        vX = vrow(X, ind)
        vy = vrow(y, ind)
        Xproto[i, :] .= colmean(vX)
        segm = segmkf(ni[i], K; rep, seed = 1234)
        pars = mpar(prior = [par.prior], alpha = [par.alpha], scalx = [par.scalx])
        model = plsqda()
        rescv = gridcv(model, vX, vy; segm, score = merrp, pars, nlv = 1:nlv).res
        vscor = rescv.y1
        u = findall(vscor .== minimum(vscor))[1]
        # Fit and store the optimized model
        fitm[i] = plsqda(vX, vy; nlv = rescv.nlv[u], prior = rescv.prior[u], alpha = rescv.alpha[u], 
            scalx = rescv.scalx[u])
    end

    # Outputs
    Protoyclaplsprobda(fitm, fitm_emb, Xproto, ni, lev, par) 
end

function predict(object::Protoyclaplsprobda, X)
    X = ensure_mat(X)
    m = nro(X)
    Q = eltype(object.Xproto)
    nproto = nro(object.Xproto)
    metric = object.par.metric
    kavg = min(object.par.kavg, nproto)  # nb prototype models to average
    h = object.par.h
    criw = object.par.criw
    squared = object.par.squared
    tolw = object.par.tolw
    # Compute the neighborhood of size kavg (inside dataset Xproto) of each new observation
    if isnothing(object.fitm_emb)
        if object.par.scalx != :none
            csx = cscale(object.Xproto; centrx = :none, scalx = object.par.scalx)
            X1 = fscale(object.Xproto, csx.scales)
            X2 = fscale(X, csx.scales)
            res = getknn(X1, X2; metric)
        else
            res = getknn(object.Xproto, X; metric, k = kavg)
        end
    else
        # Since nproto is low, a procedure is used to prevent singularity 
        # when 'metric = :mah'  
        if metric == :mah
            Tproto = transf(object.fitm_emb, object.Xproto)
            Tnew = transf(object.fitm_emb, X)
            S = covm(object.fitm_emb.T)
            Uinv = LinearAlgebra.inv!(cholesky!(Hermitian(S)).U)
            #Uinv = Diagonal(1 ./ sqrt.(diag(S)))
            res = getknn(Tproto * Uinv, Tnew * Uinv; k = kavg, metric = :eucl)
        else
            T = transf(object.fitm_emb, object.Xproto)
            res = getknn(T, transf(object.fitm_emb, X); metric, k = kavg)
        end     
    end
    listnn = res.ind

    # Compute the predictions
    listw = list(Vector{Q}, m)
    zpred = Array{String}(undef, m, kavg)
    @inbounds for i = 1:m
    #Threads.@threads for i = 1:m   
        
        s = listnn[i]
        w = winvs(res.d[i]; h, criw, squared)
        @. w[w < tolw] = tolw
        w ./= sum(w)

        @inbounds for j in eachindex(s)
            
            #coefs = object.coefs[s[j]]
            #zpred = vec(coefs.int .+ vrow(X, i:i) * coefs.B)
            #pred[i, :] .+= w[j] * zpred

            zpred[i, j] = predict(object.fitm[s[j]], vrow(X, i:i)).pred[1]
            
        end
        
        pred[i, :] .= findmaxcla(object.y[s], pweight(listw[i]).values)


        listw[i] = w 
    end
    (zpred = zpred, listnn, listd = res.d, listw = listw)
end



