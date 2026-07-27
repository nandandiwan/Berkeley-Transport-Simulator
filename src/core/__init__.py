"""Material- and geometry-agnostic NEGF + Poisson engine.

    constants   physical constants and the Fermi function
    contour     Ozaki continued-fraction equilibrium contour
    leads       Lopez-Sancho-Rubio surface GF / embedding self-energy (non-orthogonal)
    density     equilibrium arc density matrix + non-equilibrium bias window
    transport   RGF Caroli transmission and Landauer current
    poisson     separable real-space vacuum Poisson with per-atom charge clouds
    scf         the phi -> H -> n -> Poisson -> phi fixed point

Nothing in this package mentions a material, an element, a basis set or a geometry.
The dependency order is flat: constants -> contour, leads -> density -> transport,
and poisson -> scf.
"""
