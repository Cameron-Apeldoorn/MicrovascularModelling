from petsc4py import PETSc

def create_linear_solver(mesh, A_matrix, solver_type = 1, preconditioner_type = 1, manual_preconditioner = None, display = 0):
    solver = PETSc.KSP().create(mesh.comm)
    if manual_preconditioner == None:
        solver.setOperators(A_matrix)
    else:
        solver.setOperators(A_matrix, manual_preconditioner)

    if solver_type == 1:
        solver.setType("preonly")
    elif solver_type == 2:
        solver.setType("cg")
    elif solver_type == 3:
        solver.setType("gmres")
    else:
        raise SystemExit('solver_type only takes as input --- 1: preonly --- 2: cg --- 3: gmres')

    if preconditioner_type == 1:
        solver.getPC().setType("none")
    elif preconditioner_type == 2:    
        solver.getPC().setType(PETSc.PC.Type.LU)
        solver.getPC().setFactorSolverType("superlu_dist")
    elif preconditioner_type == 3:
        solver.getPC().setType("ilu")
        solver.getPC().setFactorSolverType("superlu_dist")
    elif preconditioner_type == 3:
        solver.getPC().setType("asm")
    else:
        raise SystemExit('preconditioner_type only takes as input --- 1: none --- 2: lu --- 3: ilu --- 4: asm ---')
    
    if display == 1:
        opts = PETSc.Options()
        opts["ksp_monitor"] = None
        opts["ksp_view"] = None
        solver.setFromOptions()
    elif display ==0:
        display = 0
    else:
        raise SystemExit('display only takes as input --- 0: no monitoring --- 1: monitoring ---')

    return solver