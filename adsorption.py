"""
This file is responsible for the adsorption calculations 
of the adsorbant on the metal surfaces.
"""

import argparse
import sys
from pathlib import Path

from ase.db import connect
from ase.parallel import parprint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s #noqa: E402
import helpers as h #noqa: E402

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('metal', choices= s.FCC_METALS)
    p.add_argument('ads', choices=s.ADSORBATES)
    p.add_argument('--site', choices= s.ADS_SITES, default= 'fcc')
    p.add_argument('--dry-run', action='store_true',
                   help= 'build and describe the structure, no GPAW')

    return p.parse_args()

# -------------------------------------------------------------------------------------------------------------
# Function to load rows from the reference databases
# -------------------------------------------------------------------------------------------------------------

def load_references(kind, name):
    '''
    It loads rows from the reference databases.
    kind = ['slab', 'atom']
    name = name of element
    '''

    if kind == 'slab':
        slab_eV = h.slab_energy(name)
        parprint(f'The potential energy of the slab of metal of {name} is {slab_eV}eV')
        return slab_eV

    elif kind == 'atom':
        ads_ev = h.atom_energy(name)
        parprint(f'The potential energy of the adsorbate atom of {name} is {ads_ev}eV')
        return ads_ev

    else:
        raise ValueError(kind)

# -------------------------------------------------------------------------------------------------------------
# Function to relax adsorption sites
# -------------------------------------------------------------------------------------------------------------

def relax_site(db, metal, ads, site = 'fcc'):
    """
    This function connects to a database, adds adsorbates on metal slabs, relaxes them.
    """

    ads_relax_key = {'metal': metal, 'ads': ads, 'site': site, 'ecut': s.ECUT}
    
    metal_ads_structure, _ = h.run_checkpoint(db= db, keys= ads_relax_key,
                                     compute = lambda: (h.optimise_adsorbate(metal, ads, site), {}))

    parprint(f'''The potential energy of the combined structure of {ads} adsorbate on {metal} slab
     on {site} site is {metal_ads_structure.get_potential_energy()} eV''')
    
    return metal_ads_structure

# -------------------------------------------------------------------------------------------------------------
# Function to calculate the adsorption energy
# -------------------------------------------------------------------------------------------------------------

def adsorption_energy(metal, ads, site):
    '''
    This function calculates the adsorption energy of the metal, adsorbate structure.
    '''

    db = connect(h.result_db_path('ads', metal, ads, site))
    h.clear_empty_rows(db = db)

    E_slab = load_references(kind = 'slab', name = metal)
    E_X = load_references(kind = 'atom', name = ads)
    E_slab_X = relax_site(db = db, metal = metal, ads = ads, site = site).get_potential_energy()

    E_ads = E_slab_X - E_slab - E_X

    key = {'metal': metal, 'ads': ads , 'site': site, 'ecut': s.ECUT}
    row_id = h.finished_row(db, **key).id
    db.update(id = row_id, E_ads = E_ads)

    return E_ads

def main():
    args = parse_args()

    if args.dry_run:
        atoms = h.build_adsorbate_slab(
            metal = args.metal,
            ads = args.ads,
            site = args.site
            )
        E_slab = load_references(kind = 'slab', name = args.metal)
        E_X = load_references(kind = 'atom', name = args.ads)
        
        parprint(f'''[dry-run] metal: {args.metal}, E_metal: {E_slab},
         adsorbate: {args.ads}, E_adsorbate: {E_X}, site: {args.site},
        total number of atoms: {len(atoms)}, starting height of adsorbate: {s.ADS_HEIGHT}''')

        return atoms

    else:
        E_ads = adsorption_energy(metal= args.metal, ads= args.ads, site= args.site)
        parprint(f'''The adsorption energy of {args.ads} adsorbate 
        on the {args.metal} metal surface on the {args.site} site, with 
        starting height of adsorbate: {s.ADS_HEIGHT} is {E_ads} eV''')

if __name__=='__main__':
    main()
