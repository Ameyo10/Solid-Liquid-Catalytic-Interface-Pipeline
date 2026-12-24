'''
Subsurface vacancy formation energy of a clean fcc(111) metal slab (no adsorbate).
'''

import argparse
import numpy as np
from pathlib import Path
import sys

from ase.build import fcc111
from ase.db import connect
from ase.optimize import BFGS, FIRE
from ase.parallel import parprint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s #noqa: E402
import helpers as h #noqa: E402

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument('metal', choices= s.FCC_METALS)
    p.add_argument('--dry-run', action= 'store_true',
                   help= 'build and describe the structure, no GPAW')
    return p.parse_args()

def build_vacancy_slab(metal, size = s.VACANCY_SLAB_SIZE, vacancy = True):
    '''
    Build a clean or vacancy fcc(111) slab.

    metal       - name of the metal
    size        - tuple with the size of the slab to be created
    vacancy     - boolean variable that determines if we need the vacancy in the slab or not

    Returns the atomic structure.
    '''
    atoms = fcc111(metal, size, a=h.lattice_constant(metal), vacuum=s.VACUUM)
    if metal in s.INITIAL_MAGMOMS:
        atoms.set_initial_magnetic_moments([s.INITIAL_MAGMOMS[metal]] * len(atoms))

    if vacancy:
        i_vac = [a.index for a in atoms if a.tag == 2][0]
        del atoms[i_vac]

    atoms = h.slab_constraints(atoms= atoms, bottom_fixed = True)

    return atoms

def relax_slab(db , metal, kind, fmax = s.FMAX):
    '''
    This relaxes metal slabs.

    db              - database to store the relaxed structures,
    metal           - name of the metal atom
    fmax            - the force on which the relaxation converges
    kind            - ('clean', 'vacancy')
                        this denotes the type of slab we are relaxing.

    Returns the relaxed atomic structure.
    '''

    vac = False
    if kind not in ('clean', 'vacancy'):
        raise ValueError(f"kind must be 'clean' or 'vacancy', not {kind!r}")
    
    vac = (kind == 'vacancy')

    vac_keys = {
        'metal': metal,
        'step': kind,
        'size': str(s.VACANCY_SLAB_SIZE),
        'ecut': s.ECUT
    }

    def compute():
        s.TRAJ_DIR.mkdir(parents= True, exist_ok= True)
        traj_path = str(s.TRAJ_DIR / f'relax_{kind}_{metal}.traj')
        slab = build_vacancy_slab(metal= metal, size= s.VACANCY_SLAB_SIZE, vacancy= vac)
        slab.calc = h.gpaw_calculator(f'{kind}_{metal}_relax',
                                    kpts= s.SLAB_KPTS, 
                                    symmetry = {'point_group': False})
        conv = BFGS(slab, trajectory=traj_path).run(fmax=fmax, steps= s.OPT_STEPS)
        return (slab, {'converged': bool(conv), 
                       'energy':float(slab.get_potential_energy())})

    return h.run_checkpoint(db, keys= vac_keys, compute = compute)

def vacancy_energy(E_defect, E_clean, mu):
    '''
    This function computes the vacancy energy by applying the formula:

    E_vac = E_defect + mu - E_clean

    E_defect            - Energy of the relaxed slab with the hole (N-1 atoms).
    E_clean             - Energy of relaxed perfect slab (N atoms).
    mu                  - Energy per atom in bulk.

    Returns one float in eV.
    '''

    E_vac = E_defect + mu - E_clean

    return E_vac

def reference(metal, size = s.VACANCY_SLAB_SIZE):
    '''
    This function is responsible to create the clean slab and defect slab of the metal 
    and also find the bulk energy of the metal atom - mu, stored in the databases.

    Returns clean_slab, defect_slab, mu
    '''

    clean_slab = build_vacancy_slab(
        metal= metal,
        size= s.VACANCY_SLAB_SIZE,
        vacancy= False
    )
    defect_slab = build_vacancy_slab(
        metal = metal,
        size = s.VACANCY_SLAB_SIZE,
        vacancy= True
    )

    mu = h.bulk_reference(metal= metal)

    return clean_slab, defect_slab, mu

def report_vacancy(metal, e_clean, mu, e_vac, unrelaxed, relaxed, data_clean, data_vac):
    '''
    This function prints the result and flags anything suspicious.
    It warns when the check fails.
    '''

    parprint(f'\nVacancy in {metal}(111), slab size {s.VACANCY_SLAB_SIZE}')
    parprint(f'E(clean slab)      : {e_clean:.4f} eV')
    parprint(f'E(vacancy slab)    : {data_vac["energy"]:.4f} eV')
    parprint(f'mu (bulk, per atom): {mu:.4f} eV')
    parprint(f'E_vac              : {e_vac:.3f} eV')

    disp = np.linalg.norm(relaxed.positions - unrelaxed.positions, axis=1)
    parprint(f'Largest displacement: {disp.max():.3f} Angstrom (atom {disp.argmax()})')

    if e_vac < 0:
        parprint('WARNING: E_vac is negative. Check the references.')
    if not data_vac['converged']:
        parprint(f'WARNING: the {metal} slab with the vacancy did not converge.')
    if not data_clean['converged']:
        parprint(f'WARNING: the clean {metal} slab did not converge.')
    for i, d in enumerate(disp):
        if d > 1:
            parprint(f'WARNING: atom {i} moved {d:.2f} Angstrom, it may have filled the hole.')
            
def write_summary(db, metal, e_vac, relaxed, e_clean, e_defect, mu):
    '''
    One 'summary' row in the database, with the e_vac data stored in the database.
    '''

    keys = {
        'metal': metal,
        'step': 'summary',
        'size': str(s.VACANCY_SLAB_SIZE),
        'ecut': s.ECUT}

    if h.finished_row(db, **keys) is not None:
        parprint('Summary row is already stored.')
        return

    db.write(relaxed, **keys,
             e_vac = e_vac,
             data = {
                 'e_clean': e_clean,
                 'e_defect': e_defect,
                 'mu': mu
             }
             )
    parprint('Summary row written.')

def main():

    args = parse_args()

    if args.dry_run:
        clean_slab, defect_slab, mu = reference(
            metal = args.metal, 
            size = s.VACANCY_SLAB_SIZE)

        parprint(f'Clean Slab of {args.metal}: {clean_slab}')
        parprint(f'\nSlab of {args.metal} with vacancy: {defect_slab}')
        parprint(f'\nEnergy per atom in bulk of {args.metal}: {mu}')

        return clean_slab, defect_slab, mu

    clean_slab, defect_slab, mu = reference(
        metal = args.metal, 
        size = s.VACANCY_SLAB_SIZE)
    db = connect(h.result_db_path('vacancy', args.metal))
    h.clear_empty_rows(db = db)

    clean_slab_relaxed , data_clean = relax_slab(
        db = db, metal= args.metal, fmax = s.FMAX, kind= 'clean')
    
    defect_slab_relaxed, data_vac = relax_slab(
        db = db, metal= args.metal, fmax = s.FMAX, kind= 'vacancy'
    )

    e_defect = data_vac['energy']
    e_clean = data_clean['energy']

    e_vac = vacancy_energy(e_defect, e_clean, mu)

    report_vacancy(
        metal= args.metal,
        e_clean= e_clean,
        mu = mu,
        e_vac = e_vac,
        unrelaxed = defect_slab,
        relaxed = defect_slab_relaxed,
        data_clean = data_clean,
        data_vac= data_vac
    )
    write_summary(
        db = db,
        metal= args.metal,
        e_vac= e_vac,
        relaxed= defect_slab_relaxed,
        e_clean= e_clean,
        e_defect= e_defect,
        mu = mu
    )

if __name__ == '__main__':
    main()
    