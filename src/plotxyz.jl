"""
    plotxyz(x, y, z; 
        size::Tuple{Int, Int} = (500, 300), color = nothing, perspectiveness::Q = .1, azimuth::Q = 1.275pi,
        xlabel = "", ylabel = "", zlabel = "", title = "", kwargs...) where {Q<:Float}
    plotxyz(x, y, z, group; 
        size::Tuple{Int, Int} = (500, 300), color = nothing, perspectiveness::Q = .1, azimuth::Q = 1.275pi, 
        xlabel = "", ylabel = "", zlabel = "", title = "", 
        leg::Bool = true, leg_title = "Group", kwargs...) where {Q<:Float}
3-D scatter plot of x-y-z data.
* `x` : A x-vector (n).
* `y` : A y-vector (n). 
* `z` : A y-vector (n). 
* `group` : Categorical variable defining groups (n). 
Keyword arguments:
* `size` : Size (horizontal, vertical) of the figure.
* `color` : Set color(s). If `group` if used, `color` must be a vector of same length as the number of levels in `group`.
* `perspectiveness` : See https://docs.makie.org/v0.21/reference/blocks/axis3.
* `azimuth` : See https://docs.makie.org/v0.21/reference/blocks/axis3. 
*  `xlabel` : Label for the x-axis.
*  `ylabel` : Label for the y-axis.
*  `zlabel` : Label for the z-axis.
*  `title` : Title of the graphic.
* `leg` : Boolean. If `group` is used, display a legend or not.
* `leg_title` : Title of the legend.
* `kwargs` : Optional arguments to pass in function `scatter` of Makie.

To use the function, a backend (e.g., CairoMakie) has to be specified.

# Examples
```julia
using Jchemo, CairoMakie, GLMakie
n = 1000
x = randn(n)
y = randn(n)
z = randn(n)
v = 10 * x +randn(n)
group = rand(["A", "B", "C"], n)
lev = sort(unique(group))
nlev = length(lev)
s = group .== "B"
x[s] .+= 10 ;
s = group .== "C"
x[s] .+= 20 ;

GLMakie.activate!()
#CairoMakie.activate!()

plotxyz(x, y, z; size = (500, 300), markersize = 10, xlabel = "V1").f
plotxyz(x, y, z; size = (500, 300), color = (:red, .3), markersize = 10, xlabel = "V1").f

plotxyz(x, y, z, group; size = (500, 300), markersize = 10, xlabel = "V1").f
plotxyz(x, y, z, group; size = (500, 300), markersize = 10, xlabel = "V1", alpha = .3).f

color = [(:red, .3); (:blue, .3); (:green, .3)]
#color = cgrad(:Dark2_5; categorical = true, alpha = .3)[1:nlev]
plotxyz(x, y, z, group; size = (500, 300), color, leg = true, markersize = 10, xlabel = "V1").f

# With a color bar
colm = cgrad(:default; alpha = 0.6)
#colm = cgrad(:viridis; alpha = 0.6)
#colm = cgrad([:blue, :red]; alpha = 0.6)
f = Figure()
f, ax = plotxyz(x, y, z; color = v, colormap = colm, xlabel = "v1", ylabel = "v2", zlabel = "v3")
Colorbar(f[1, 2]; colormap = colm, label = "v", limits = (minimum(v), maximum(v)), 
    height = Relative(0.7), flipaxis = true)
f
```
""" 
function plotxyz(x, y, z; 
        size::Tuple{Int, Int} = (500, 300), color = nothing, perspectiveness::Q = .1, azimuth::Q = 1.275pi,
        xlabel = "", ylabel = "", zlabel = "", title = "", kwargs...) where {Q<:Float}
    x = vec(x)
    y = ensure_vec(y)
    z = vec(z)
    f = Figure(; size)
    ax = Axis3(f[1, 1]; xlabel, ylabel, zlabel, title, perspectiveness, azimuth) 
    if isnothing(color) ; color = (:blue, .3) ; end
    scatter!(ax, x, y, z; color, kwargs...)
    f[1, 1] = ax
    (f = f, ax)
end

function plotxyz(x, y, z, group; 
        size::Tuple{Int, Int} = (500, 300), color = nothing, perspectiveness::Q = .1, azimuth::Q = 1.275pi, 
        xlabel = "", ylabel = "", zlabel = "", title = "", 
        leg::Bool = true, leg_title = "Group", kwargs...) where {Q<:Float}
    x = vec(x)
    y = ensure_vec(y)
    z = vec(z)
    lev = sort(unique(group))
    @assert isnothing(color) || (length(color) == length(lev)) "Argument 'color' must be 'nothing' or a vector of length equal to the nb. of group levels."
    lab = string.(lev)    
    f = Figure(; size)
    ax = Axis3(f[1, 1]; xlabel, ylabel, zlabel, title, perspectiveness, azimuth)
    if isnothing(color)
        @inbounds for i in eachindex(lev)
            s = group .== lev[i]
            scatter!(ax, x[s], y[s], z[s]; label = lab[i], kwargs...)
        end
        if leg
            #axislegend(ax, leg_title; position = :rc, nbanks = 1, rowgap = 10, framevisible = false)
            f[1, 2] = Legend(f, ax, leg_title; nbanks = 1, rowgap = 10, framevisible = false) 
        end
    else
        @inbounds for i in eachindex(lev)
            s = group .== lev[i]
            scatter!(ax, x[s], y[s], z[s]; label = lab[i], color = color[i], kwargs...)
        end
        if leg
            elt = [MarkerElement(color = color[i], marker = '●', markersize = 10) for i in eachindex(lev)]
            #Legend(f[1, 2], elt, lev, leg_title; nbanks = 1, rowgap = 10, framevisible = false)
            f[1, 2] = Legend(f, elt, lev, leg_title; nbanks = 1, rowgap = 10, framevisible = false)
        end
    end
    (f = f, ax = ax, lev = lev)
end

