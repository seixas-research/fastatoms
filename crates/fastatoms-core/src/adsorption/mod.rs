pub mod sites {
    use std::collections::BTreeMap;
    use std::fmt;

    use crate::core::atoms::Atoms;
    use crate::core::cell::Cell;
    use crate::core::elements::covalent_radius;
    use crate::core::neighbor_list::{build_neighbor_list, NeighborListOptions};
    use crate::core::vec3::{cross, dot, Mat3, Vec3};
    use crate::error::{FastAtomsError, Result};

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum SiteType {
        Atop,
        Bridge,
        Hollow,
        FourFold,
    }

    pub fn site_type_name(stype: SiteType) -> &'static str {
        match stype {
            SiteType::Atop => "atop",
            SiteType::Bridge => "bridge",
            SiteType::Hollow => "hollow",
            SiteType::FourFold => "4-fold",
        }
    }

    pub fn site_type_from_string(name: &str) -> Result<SiteType> {
        let key: String = name
            .chars()
            .filter(|c| *c != '-' && *c != '_' && *c != ' ')
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match key.as_str() {
            "atop" | "top" | "ontop" => Ok(SiteType::Atop),
            "bridge" => Ok(SiteType::Bridge),
            "hollow" | "threefold" | "3fold" => Ok(SiteType::Hollow),
            "fourfold" | "4fold" => Ok(SiteType::FourFold),
            _ => Err(FastAtomsError::adsorption(format!(
                "'{}' is not a site type; use atop, bridge, hollow or 4-fold",
                name
            ))),
        }
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct AdsorptionSite {
        pub rtype: SiteType,
        pub position: Vec3,
        pub normal: Vec3,
        pub centre: Vec3,
        pub atoms: Vec<usize>,
        pub unique: usize,
    }

    impl Default for SiteType {
        fn default() -> Self {
            Self::Atop
        }
    }

    impl AdsorptionSite {
        pub fn to_string_repr(&self) -> String {
            let list: Vec<String> = self.atoms.iter().map(|a| a.to_string()).collect();
            format!("{}({})", site_type_name(self.rtype), list.join(","))
        }
    }

    impl fmt::Display for AdsorptionSite {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct SiteOptions {
        pub height: f64,
        pub bond_scale: f64,
        pub surface_coordination: i32,
        pub atop: bool,
        pub bridge: bool,
        pub hollow: bool,
        pub four_fold: bool,
        pub clearance: f64,
        pub tolerance: f64,
    }

    impl Default for SiteOptions {
        fn default() -> Self {
            Self {
                height: 2.0,
                bond_scale: 1.25,
                surface_coordination: 0,
                atop: true,
                bridge: true,
                hollow: true,
                four_fold: true,
                clearance: 0.75,
                tolerance: 0.05,
            }
        }
    }

    fn normalised(v: Vec3) -> Vec3 {
        let length = v.norm();
        if length > 1e-12 {
            v / length
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        }
    }

    fn displacement(atoms: &Atoms, a: Vec3, b: Vec3) -> Vec3 {
        let mut d = b - a;
        let pbc = atoms.pbc();
        if (pbc[0] || pbc[1] || pbc[2]) && atoms.cell().is_invertible() {
            d = atoms.cell().minimum_image(d);
        }
        d
    }

    fn separation(atoms: &Atoms, a: Vec3, b: Vec3) -> f64 {
        displacement(atoms, a, b).norm()
    }

    pub fn molecule(name: &str) -> Result<Atoms> {
        let make = |syms: &[&str], pos: &[f64]| -> Result<Atoms> {
            let s: Vec<String> = syms.iter().map(|x| (*x).to_string()).collect();
            Atoms::from_symbols(&s, pos.to_vec(), Cell::default())
        };
        match name {
            "H" => make(&["H"], &[0.0, 0.0, 0.0]),
            "O" => make(&["O"], &[0.0, 0.0, 0.0]),
            "N" => make(&["N"], &[0.0, 0.0, 0.0]),
            "C" => make(&["C"], &[0.0, 0.0, 0.0]),
            "OH" => make(&["O", "H"], &[0.0, 0.0, 0.0, 0.0, 0.0, 0.97]),
            "CO" => make(&["C", "O"], &[0.0, 0.0, 0.0, 0.0, 0.0, 1.13]),
            "NO" => make(&["N", "O"], &[0.0, 0.0, 0.0, 0.0, 0.0, 1.15]),
            "O2" => make(&["O", "O"], &[0.0, 0.0, 0.0, 0.0, 0.0, 1.21]),
            "H2" => make(&["H", "H"], &[0.0, 0.0, 0.0, 0.0, 0.0, 0.74]),
            "N2" => make(&["N", "N"], &[0.0, 0.0, 0.0, 0.0, 0.0, 1.10]),
            "OOH" => make(
                &["O", "O", "H"],
                &[0.0, 0.0, 0.0, 0.0, 1.10, 0.79, 0.0, 0.83, 1.62],
            ),
            "H2O" => make(
                &["O", "H", "H"],
                &[0.0, 0.0, 0.0, 0.76, 0.0, 0.59, -0.76, 0.0, 0.59],
            ),
            "CH3" => make(
                &["C", "H", "H", "H"],
                &[
                    0.0, 0.0, 0.0, 1.03, 0.0, 0.36, -0.51, 0.89, 0.36, -0.51, -0.89, 0.36,
                ],
            ),
            _ => Err(FastAtomsError::adsorption(format!(
                "'{}' is not one of the built-in adsorbates; build the Atoms yourself and pass it in",
                name
            ))),
        }
    }

    pub fn known_molecules() -> Vec<String> {
        vec![
            "H", "O", "N", "C", "OH", "CO", "NO", "O2", "H2", "N2", "OOH", "H2O", "CH3",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    }

    #[derive(Clone, Debug)]
    pub struct AdsorptionFinder {
        surface: Atoms,
        options: SiteOptions,
        sites: Vec<AdsorptionSite>,
        surface_atoms: Vec<usize>,
        unique: Vec<usize>,
        equivalent: Vec<Vec<usize>>,
    }

    impl AdsorptionFinder {
        pub fn new(surface: Atoms, options: SiteOptions) -> Result<Self> {
            if surface.empty() {
                return Err(FastAtomsError::adsorption(
                    "there is no surface to find sites on",
                ));
            }
            if !(options.height > 0.0) {
                return Err(FastAtomsError::adsorption(
                    "the adsorption height must be positive",
                ));
            }
            if !(options.bond_scale > 0.0) {
                return Err(FastAtomsError::adsorption(
                    "the bond scale must be positive",
                ));
            }

            let mut radii = Vec::with_capacity(surface.size());
            let mut largest = 0.0f64;
            for k in 0..surface.size() {
                let radius = covalent_radius(surface.number(k))? * options.bond_scale;
                radii.push(radius);
                largest = largest.max(radius);
            }

            let list = build_neighbor_list(
                &surface,
                &NeighborListOptions {
                    per_atom_cutoffs: radii,
                    cutoff: 2.0 * largest,
                    full: true,
                    store_vectors: true,
                    store_distances: true,
                    ..NeighborListOptions::default()
                },
            )?;
            if list.empty() {
                return Err(FastAtomsError::adsorption(
                    "no bonds were found at this bond scale, so there is no surface topology to work from; try a larger bond_scale",
                ));
            }

            let n = surface.size();
            let mut bonded = vec![Vec::<usize>::new(); n];
            let mut outward = vec![Vec3::default(); n];
            for p in 0..list.size() {
                let a = list.i[p] as usize;
                let b = list.j[p] as usize;
                bonded[a].push(b);
                let to_neighbour = Vec3::load(&list.vectors[3 * p..3 * p + 3]);
                let unit = normalised(to_neighbour);
                outward[a] -= unit;
            }
            for direction in &mut outward {
                *direction = normalised(*direction);
            }

            let highest = bonded.iter().map(|b| b.len()).max().unwrap_or(0);
            let threshold = if options.surface_coordination > 0 {
                options.surface_coordination as usize
            } else {
                highest.saturating_sub(1)
            };

            let mut surface_atoms = Vec::new();
            for k in 0..n {
                if bonded[k].len() <= threshold {
                    surface_atoms.push(k);
                }
            }
            if surface_atoms.is_empty() {
                return Err(FastAtomsError::adsorption(
                    "no atom was judged to be on the surface; every one has the highest coordination, so this looks like bulk",
                ));
            }
            let mut exposed = vec![false; n];
            for &k in &surface_atoms {
                exposed[k] = true;
            }

            let make_site = |rtype: SiteType, mut group: Vec<usize>| -> AdsorptionSite {
                group.sort_unstable();
                let anchor = surface.position(group[0]);
                let mut offset = Vec3::default();
                let mut normal = Vec3::default();
                for &member in &group {
                    offset += displacement(&surface, anchor, surface.position(member));
                    normal += outward[member];
                }
                let count = group.len() as f64;
                let centre = anchor + offset / count;
                let norm_unit = normalised(normal);
                let position = centre + norm_unit * options.height;
                AdsorptionSite {
                    rtype,
                    position,
                    normal: norm_unit,
                    centre,
                    atoms: group,
                    unique: 0,
                }
            };

            let minimum_clearance = options.clearance * options.height;
            let is_clear = |site: &AdsorptionSite| -> bool {
                if site.normal.norm() < 0.5 {
                    return false;
                }
                for k in 0..n {
                    if separation(&surface, site.position, surface.position(k)) < minimum_clearance
                    {
                        return false;
                    }
                }
                true
            };

            let are_bonded = |a: usize, b: usize| -> bool { bonded[a].contains(&b) };

            let mut sites = Vec::new();
            if options.atop {
                for &a in &surface_atoms {
                    let site = make_site(SiteType::Atop, vec![a]);
                    if is_clear(&site) {
                        sites.push(site);
                    }
                }
            }
            if options.bridge {
                for &a in &surface_atoms {
                    for &b in &bonded[a] {
                        if b <= a || !exposed[b] {
                            continue;
                        }
                        let site = make_site(SiteType::Bridge, vec![a, b]);
                        if is_clear(&site) {
                            sites.push(site);
                        }
                    }
                }
            }
            if options.hollow {
                for &a in &surface_atoms {
                    for &b in &bonded[a] {
                        if b <= a || !exposed[b] {
                            continue;
                        }
                        for &c in &bonded[b] {
                            if c <= b || !exposed[c] || !are_bonded(a, c) {
                                continue;
                            }
                            let site = make_site(SiteType::Hollow, vec![a, b, c]);
                            if is_clear(&site) {
                                sites.push(site);
                            }
                        }
                    }
                }
            }
            if options.four_fold {
                for &a in &surface_atoms {
                    for &b in &bonded[a] {
                        if b <= a || !exposed[b] {
                            continue;
                        }
                        for &c in &bonded[b] {
                            if c == a || !exposed[c] || are_bonded(a, c) {
                                continue;
                            }
                            for &d in &bonded[c] {
                                if d <= a || d == b || !exposed[d] || d < b {
                                    continue;
                                }
                                if !are_bonded(d, a) || are_bonded(d, b) {
                                    continue;
                                }
                                let site = make_site(SiteType::FourFold, vec![a, b, c, d]);
                                if is_clear(&site) {
                                    sites.push(site);
                                }
                            }
                        }
                    }
                }
            }

            // Deduplicate sites using exact 2D layer-group symmetry orbits when
            // the slab is periodic, falling back to sorted distance fingerprints
            // for non-periodic clusters or surfaces without detected symmetry.
            let mut unique = Vec::new();
            let mut equivalent: Vec<Vec<usize>> = Vec::new();
            let mut used_symmetry = false;

            let pbc = surface.pbc();
            if (pbc[0] || pbc[1] || pbc[2]) && surface.cell().is_invertible() && !sites.is_empty() {
                if let Ok(lg) = crate::symmetry::subperiodic::find_layer_group(
                    &surface,
                    options.tolerance.max(1e-3),
                ) {
                    if !lg.operations.is_empty() {
                        used_symmetry = true;
                        let cell = surface.cell();
                        let inv_cell = *cell.inverse_matrix();
                        let site_frac: Vec<Vec3> =
                            sites.iter().map(|s| s.position * inv_cell).collect();
                        let mut assigned = vec![None; sites.len()];

                        for i in 0..sites.len() {
                            if assigned[i].is_some() {
                                continue;
                            }
                            let class_id = unique.len();
                            unique.push(i);
                            let mut orbit = Vec::new();
                            for op in &lg.operations {
                                // Only operations that preserve the exposed surface side (+normal)
                                // map top-surface sites to equivalent top-surface sites.
                                if op.rotation[(lg.normal_axis, lg.normal_axis)] < 0.5 {
                                    continue;
                                }
                                let mapped = crate::symmetry::subperiodic::apply_layer_op(
                                    op,
                                    site_frac[i],
                                    lg.normal_axis,
                                );
                                let mapped_cart = cell.cartesian(mapped);
                                for j in i..sites.len() {
                                    if assigned[j].is_some() || sites[j].rtype != sites[i].rtype {
                                        continue;
                                    }
                                    if separation(&surface, mapped_cart, sites[j].position)
                                        <= options.tolerance * 2.0
                                    {
                                        assigned[j] = Some(class_id);
                                        sites[j].unique = class_id;
                                        orbit.push(j);
                                    }
                                }
                            }
                            if assigned[i].is_none() {
                                assigned[i] = Some(class_id);
                                sites[i].unique = class_id;
                                orbit.push(i);
                            }
                            orbit.sort_unstable();
                            orbit.dedup();
                            equivalent.push(orbit);
                        }
                    }
                }
            }

            if !used_symmetry {
                let mut fingerprints = Vec::with_capacity(sites.len());
                for site in &sites {
                    let mut print = Vec::with_capacity(1 + 2 * n);
                    print.push(site.rtype as i64);
                    let mut neighbours_of: Vec<(f64, i32)> = (0..n)
                        .map(|k| {
                            (
                                separation(&surface, site.position, surface.position(k)),
                                surface.number(k),
                            )
                        })
                        .collect();
                    neighbours_of
                        .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    for (distance, number) in neighbours_of {
                        print.push((distance / options.tolerance).round() as i64);
                        print.push(number as i64);
                    }
                    fingerprints.push(print);
                }

                let mut seen: BTreeMap<Vec<i64>, usize> = BTreeMap::new();
                for (k, fp) in fingerprints.into_iter().enumerate() {
                    let class_id = if let Some(&existing) = seen.get(&fp) {
                        existing
                    } else {
                        let id = unique.len();
                        unique.push(k);
                        equivalent.push(Vec::new());
                        seen.insert(fp, id);
                        id
                    };
                    sites[k].unique = class_id;
                    equivalent[class_id].push(k);
                }
            }

            Ok(Self {
                surface,
                options,
                sites,
                surface_atoms,
                unique,
                equivalent,
            })
        }

        pub fn surface(&self) -> &Atoms {
            &self.surface
        }

        pub fn options(&self) -> &SiteOptions {
            &self.options
        }

        pub fn sites(&self) -> &[AdsorptionSite] {
            &self.sites
        }

        pub fn surface_atoms(&self) -> &[usize] {
            &self.surface_atoms
        }

        pub fn unique_sites(&self) -> &[usize] {
            &self.unique
        }

        pub fn equivalent_sites(&self, unique: usize) -> Result<&[usize]> {
            self.equivalent.get(unique).map(|v| v.as_slice()).ok_or_else(|| {
                FastAtomsError::adsorption(format!(
                    "there are {} unique sites, so {} is not one",
                    self.equivalent.len(),
                    unique
                ))
            })
        }

        pub fn sites_of_type(&self, stype: SiteType, unique_only: bool) -> Vec<usize> {
            if unique_only {
                self.unique
                    .iter()
                    .copied()
                    .filter(|&idx| self.sites[idx].rtype == stype)
                    .collect()
            } else {
                (0..self.sites.len())
                    .filter(|&k| self.sites[k].rtype == stype)
                    .collect()
            }
        }

        pub fn summary(&self) -> String {
            let mut counts: BTreeMap<SiteType, (i32, i32)> = BTreeMap::new();
            for site in &self.sites {
                counts.entry(site.rtype).or_default().0 += 1;
            }
            for &idx in &self.unique {
                counts.entry(self.sites[idx].rtype).or_default().1 += 1;
            }
            let mut out = format!(
                "{} atoms, {} on the surface; {} sites, {} unique",
                self.surface.size(),
                self.surface_atoms.len(),
                self.sites.len(),
                self.unique.len()
            );
            for (stype, (total, uniq)) in counts {
                out.push_str(&format!(
                    "\n  {}: {} sites, {} unique",
                    site_type_name(stype),
                    total,
                    uniq
                ));
            }
            out
        }

        pub fn place_atom(&self, symbol: &str, site: usize) -> Result<Atoms> {
            if site >= self.sites.len() {
                return Err(FastAtomsError::adsorption(format!(
                    "there are {} sites, so {} is not one",
                    self.sites.len(),
                    site
                )));
            }
            let mut out = self.surface.clone();
            out.append_symbol(symbol, self.sites[site].position)?;
            Ok(out)
        }

        pub fn place(
            &self,
            adsorbate: &Atoms,
            site: usize,
            binding_atom: usize,
            anchor: isize,
        ) -> Result<Atoms> {
            self.place_many(adsorbate, &[site], binding_atom, anchor)
        }

        pub fn place_many(
            &self,
            adsorbate: &Atoms,
            sites: &[usize],
            binding_atom: usize,
            anchor: isize,
        ) -> Result<Atoms> {
            if adsorbate.empty() {
                return Err(FastAtomsError::adsorption("the adsorbate is empty"));
            }
            if binding_atom >= adsorbate.size() {
                return Err(FastAtomsError::adsorption(format!(
                    "the adsorbate has {} atoms, so {} cannot be the binding one",
                    adsorbate.size(),
                    binding_atom
                )));
            }
            if anchor >= 0 && (anchor as usize) >= adsorbate.size() {
                return Err(FastAtomsError::adsorption(
                    "the anchor atom is outside the adsorbate",
                ));
            }
            if anchor >= 0 && (anchor as usize) == binding_atom {
                return Err(FastAtomsError::adsorption(
                    "the anchor and the binding atom cannot be the same; there would be no direction to orient along",
                ));
            }

            let binding = adsorbate.position(binding_atom);
            let mut axis = Vec3::default();
            if adsorbate.size() > 1 {
                if anchor >= 0 {
                    axis = adsorbate.position(anchor as usize) - binding;
                } else {
                    for k in 0..adsorbate.size() {
                        if k == binding_atom {
                            continue;
                        }
                        axis += adsorbate.position(k) - binding;
                    }
                }
            }
            let orientable = axis.norm() > 1e-9;
            let from = if orientable {
                normalised(axis)
            } else {
                Vec3::new(0.0, 0.0, 1.0)
            };

            let mut out = self.surface.clone();
            for &index in sites {
                if index >= self.sites.len() {
                    return Err(FastAtomsError::adsorption(format!(
                        "there are {} sites, so {} is not one",
                        self.sites.len(),
                        index
                    )));
                }
                let site = &self.sites[index];
                let to = site.normal;

                let mut rotation = Mat3::identity();
                if orientable {
                    let axis_of = cross(from, to);
                    let sine = axis_of.norm();
                    let cosine = dot(from, to);
                    if sine > 1e-9 {
                        let k = normalised(axis_of);
                        let cross_matrix =
                            Mat3::new(0.0, -k.z, k.y, k.z, 0.0, -k.x, -k.y, k.x, 0.0);
                        let squared = cross_matrix * cross_matrix;
                        for c in 0..9 {
                            rotation.m[c] +=
                                cross_matrix.m[c] * sine + squared.m[c] * (1.0 - cosine);
                        }
                        rotation = rotation.transposed();
                    } else if cosine < 0.0 {
                        let helper = if from.z.abs() < 0.9 {
                            Vec3::new(0.0, 0.0, 1.0)
                        } else {
                            Vec3::new(1.0, 0.0, 0.0)
                        };
                        let k = normalised(cross(from, helper));
                        rotation = Mat3::diagonal(-1.0, -1.0, -1.0);
                        for r in 0..3 {
                            for c in 0..3 {
                                rotation[(r, c)] += 2.0 * k[r] * k[c];
                            }
                        }
                    }
                }

                for k in 0..adsorbate.size() {
                    let relative = adsorbate.position(k) - binding;
                    let turned = relative * rotation;
                    out.append(adsorbate.number(k), site.position + turned)?;
                }
            }
            Ok(out)
        }

        pub fn trajectory(
            &self,
            adsorbate: &Atoms,
            unique_only: bool,
            binding_atom: usize,
            anchor: isize,
        ) -> Result<Vec<Atoms>> {
            if unique_only {
                let mut frames = Vec::with_capacity(self.unique.len());
                for &index in &self.unique {
                    frames.push(self.place(adsorbate, index, binding_atom, anchor)?);
                }
                Ok(frames)
            } else {
                let mut frames = Vec::with_capacity(self.sites.len());
                for k in 0..self.sites.len() {
                    frames.push(self.place(adsorbate, k, binding_atom, anchor)?);
                }
                Ok(frames)
            }
        }

        pub fn trajectory_atom(&self, symbol: &str, unique_only: bool) -> Result<Vec<Atoms>> {
            let atom = Atoms::from_symbols(&[symbol.into()], vec![0.0, 0.0, 0.0], Cell::default())?;
            self.trajectory(&atom, unique_only, 0, -1)
        }

        fn spread_order(&self, candidates: &[usize]) -> Result<Vec<usize>> {
            let pool: Vec<usize> = if candidates.is_empty() {
                (0..self.sites.len()).collect()
            } else {
                candidates.to_vec()
            };
            for &index in &pool {
                if index >= self.sites.len() {
                    return Err(FastAtomsError::adsorption(format!(
                        "site {} does not exist",
                        index
                    )));
                }
            }
            if pool.is_empty() {
                return Ok(pool);
            }

            let mut order = Vec::with_capacity(pool.len());
            let mut taken = vec![false; pool.len()];
            order.push(pool[0]);
            taken[0] = true;

            let mut closest = vec![f64::INFINITY; pool.len()];
            while order.len() < pool.len() {
                let last = self.sites[*order.last().unwrap()].position;
                let mut best = pool.len();
                let mut best_distance = -1.0f64;
                for k in 0..pool.len() {
                    if taken[k] {
                        continue;
                    }
                    closest[k] = closest[k].min(separation(
                        &self.surface,
                        self.sites[pool[k]].position,
                        last,
                    ));
                    if closest[k] > best_distance {
                        best_distance = closest[k];
                        best = k;
                    }
                }
                if best == pool.len() {
                    break;
                }
                taken[best] = true;
                order.push(pool[best]);
            }
            Ok(order)
        }

        pub fn coverage_series(
            &self,
            adsorbate: &Atoms,
            candidates: &[usize],
            steps: i32,
            binding_atom: usize,
            anchor: isize,
        ) -> Result<Vec<Atoms>> {
            let order = self.spread_order(candidates)?;
            if order.is_empty() {
                return Err(FastAtomsError::adsorption(
                    "there are no candidate sites to cover",
                ));
            }
            let wanted = if steps > 0 {
                order.len().min(steps as usize)
            } else {
                order.len()
            };
            let mut frames = Vec::with_capacity(wanted);
            for k in 1..=wanted {
                frames.push(self.place_many(adsorbate, &order[..k], binding_atom, anchor)?);
            }
            Ok(frames)
        }

        pub fn coverage_fractions(&self, candidates: &[usize], steps: i32) -> Result<Vec<f64>> {
            let order = self.spread_order(candidates)?;
            let wanted = if steps > 0 {
                order.len().min(steps as usize)
            } else {
                order.len()
            };
            let denom = self.surface_atoms.len() as f64;
            Ok((1..=wanted).map(|k| (k as f64) / denom).collect())
        }
    }
}

pub use sites::*;
