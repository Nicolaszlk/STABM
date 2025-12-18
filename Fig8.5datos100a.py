import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
import warnings
import os
from itertools import product
from joblib import Parallel, delayed
from scipy.interpolate import interp1d

# --- Supresión de Advertencias ---
warnings.filterwarnings('ignore', category=RuntimeWarning)

# =============================================================================
# 1. CLASE DEL MODELO (Versión Corregida)
# =============================================================================
class SettlementModel:
    def __init__(self, num_patches=100, num_agents=100, basic_fitness=10,
                 cooperation_benefit=0.5, payoff_variance=1, repro_rate=0.05,
                 death_param1=1.2, death_param2=5, threshold_c=3,
                 h_interaction_range=1,
                 decision_frequency_z=0.5, v_spatial_std=0, sample_proportion_k=1.0,
                 K_lo=10, K_hi=400,
                 climate_file="titicaca_precip_estimate.csv", 
                 start_year=800,
                 end_year=1200,
                 total_steps=400):

        self.num_patches = num_patches
        self.initial_num_agents = int(num_agents)
        self.basic_fitness = basic_fitness
        self.cooperation_benefit = cooperation_benefit
        self.payoff_variance = payoff_variance
        self.repro_rate = repro_rate
        self.death_param1 = death_param1
        self.death_param2 = death_param2
        self.threshold_c = threshold_c
        self.h_interaction_range = h_interaction_range
        self.sample_proportion_k = sample_proportion_k
        self.decision_frequency_z = decision_frequency_z
        self.K_lo = K_lo
        self.K_hi = K_hi
        self.v_spatial_std = v_spatial_std
        
        # Parámetros climáticos
        self.climate_file = climate_file
        self.start_year = start_year
        self.end_year = end_year
        self.total_steps = total_steps
        
        # FIX: Validar que total_steps > 0
        if self.total_steps <= 0:
            raise ValueError("total_steps debe ser mayor a 0")
        
        self.years_per_step = (end_year - start_year) / self.total_steps
        
        self.climate_interp = None
        self.spatial_quality_multipliers = np.ones(self.num_patches)

        self.agent_locations = np.array([], dtype=int)
        self.patch_resources = np.zeros(self.num_patches, dtype=float)
        self.population_by_patch = np.zeros(self.num_patches, dtype=int)
        self.agent_fitness_values = np.array([])
        self.history = []
        self.patch_history = []
        
        # FIX: Añadir flag para evitar doble inicialización
        self._initialized = False
        
        self.setup()

    def setup(self):
        """Inicialización del modelo (llamado una sola vez)"""
        if self._initialized:
            return
            
        # 1. Cargar datos climáticos
        self._load_and_prepare_climate()

        # 2. Configurar heterogeneidad espacial
        if self.v_spatial_std > 0:
            noise = np.random.normal(0, self.v_spatial_std / 100.0, self.num_patches)
            self.spatial_quality_multipliers = 1.0 + noise
            self.spatial_quality_multipliers = np.clip(self.spatial_quality_multipliers, 0.1, 2.0)
        else:
            self.spatial_quality_multipliers = np.ones(self.num_patches)

        # 3. Inicializar agentes
        current_num_agents = max(1, self.initial_num_agents)
        self.agent_locations = np.random.randint(0, self.num_patches, size=current_num_agents)
        self.population_by_patch.fill(0)
        np.add.at(self.population_by_patch, self.agent_locations, 1)
        self.agent_fitness_values = np.zeros(current_num_agents)
        
        # FIX: Inicializar recursos DESPUÉS de agentes
        # Nota: No llamamos _update_resources aquí porque run() lo hará en step 0
        
        self._initialized = True

    def _load_and_prepare_climate(self):
        """Carga y prepara datos climáticos con mejor manejo de errores"""
        try:
            # FIX: Validar existencia del archivo primero
            if not os.path.exists(self.climate_file):
                raise FileNotFoundError(f"Archivo no encontrado: {self.climate_file}")
            
            df = pd.read_csv(self.climate_file)
            
            # FIX: Validación más robusta de columnas
            required_cols = ['Year', 'Titicaca_Estimate']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Columnas faltantes en CSV: {missing_cols}")
            
            df_filtered = df[(df['Year'] >= self.start_year) & (df['Year'] <= self.end_year)].copy()
            
            if len(df_filtered) == 0:
                raise ValueError(
                    f"No hay datos entre {self.start_year} y {self.end_year}. "
                    f"Rango disponible: {df['Year'].min()}-{df['Year'].max()}"
                )

            # Crear función de interpolación
            self.climate_interp = interp1d(
                df_filtered['Year'], 
                df_filtered['Titicaca_Estimate'], 
                kind='linear',
                bounds_error=False,
                fill_value=(df_filtered['Titicaca_Estimate'].iloc[0], 
                            df_filtered['Titicaca_Estimate'].iloc[-1])
            )
            
            # Guardar rango para normalización
            self.precip_min = df_filtered['Titicaca_Estimate'].min()
            self.precip_max = df_filtered['Titicaca_Estimate'].max()
            
            print("Clima cargado: {len(df_filtered)} años, rango precipitación: "
                  "{self.precip_min:.2f}-{self.precip_max:.2f}")
            
        except Exception as e:
            print("ERROR al cargar clima: {e}")
            print("Usando clima constante como fallback.")
            self.climate_interp = lambda x: 0.5
            self.precip_min = 0
            self.precip_max = 1

    def _update_resources_from_climate(self, step_idx):
        """Actualiza recursos basado en el clima del paso actual"""
        # FIX: Validar step_idx
        if step_idx < 0 or step_idx >= self.total_steps:
            print(f"Advertencia: step_idx {step_idx} fuera de rango [0, {self.total_steps})")
            step_idx = np.clip(step_idx, 0, self.total_steps - 1)
        
        current_year = self.start_year + (step_idx * self.years_per_step)
        current_year = np.clip(current_year, self.start_year, self.end_year)
        
        precip_index = float(self.climate_interp(current_year))
        
        # Normalizar precipitación a [0, 1]
        denom = self.precip_max - self.precip_min
        if denom < 1e-9: 
            denom = 1.0  # FIX: Evitar división por cero
        
        norm_precip = (precip_index - self.precip_min) / denom
        norm_precip = np.clip(norm_precip, 0, 1)
        
        # Mapear a K global
        global_K = self.K_lo + (self.K_hi - self.K_lo) * norm_precip
        
        # Aplicar heterogeneidad espacial
        self.patch_resources = global_K * self.spatial_quality_multipliers
        self.patch_resources = np.clip(self.patch_resources, 0, self.K_hi * 2.0)

    def step(self, current_step_num, total_steps_in_run=None):
        """Ejecuta un paso de simulación"""
        # FIX: Eliminar parámetro no usado
        if len(self.agent_locations) == 0:
            self._record_history()
            return
        
        # 1. Actualizar recursos basado en clima
        self._update_resources_from_climate(current_step_num)

        # 2. Calcular fitness inicial (solo una vez)
        self.agent_fitness_values = self._calculate_fitness_per_agent_in_patches()
        
        # 3. Toma de decisiones de movimiento
        if np.random.random() < self.decision_frequency_z:
            self._agent_movement_decision()
        
        # 4. Actualizar población por parche después del movimiento
        self.population_by_patch.fill(0)
        if len(self.agent_locations) > 0:
            np.add.at(self.population_by_patch, self.agent_locations, 1)

        # 5. Recalcular fitness después del movimiento
        self.agent_fitness_values = self._calculate_fitness_per_agent_in_patches()
        
        # 6. Reproducción y muerte
        self._reproduction_and_death()

        # 7. Actualizar población final
        self.population_by_patch.fill(0)
        if len(self.agent_locations) > 0:
            np.add.at(self.population_by_patch, self.agent_locations, 1)
        
        # 8. Registrar estado
        self._record_history()

    def _calculate_fitness_per_agent_in_patches(self):
        """Calcula fitness para cada agente basado en recursos del parche"""
        if len(self.agent_locations) == 0:
            return np.array([])
        
        patch_fitness_values = np.zeros(self.num_patches)
        
        for i in range(self.num_patches):
            num_agents_in_patch = int(self.population_by_patch[i])
            
            if num_agents_in_patch > 0:
                # Beneficio de cooperación
                coop_term = np.power(max(0, num_agents_in_patch - 1), self.cooperation_benefit)
                mean_demand = self.basic_fitness + coop_term
                
                # Varianza en demanda
                std_dev = np.sqrt(self.payoff_variance) if self.payoff_variance > 0 else 0
                demands = np.random.normal(mean_demand, std_dev, num_agents_in_patch)
                total_demand = np.sum(np.maximum(0, demands))  # FIX: Evitar demandas negativas
                
                # Fitness per cápita
                available_resources = min(total_demand, self.patch_resources[i])
                patch_fitness_values[i] = max(0, available_resources / num_agents_in_patch)
        
        return patch_fitness_values[self.agent_locations]

    def _get_neighbors_indices(self, focal_patch_idx):
        """Retorna índices de parches vecinos dentro del rango de interacción"""
        if self.h_interaction_range >= self.num_patches / 2:
            return np.arange(self.num_patches)
        
        patches = np.arange(self.num_patches)
        distances = np.abs(patches - focal_patch_idx)
        circular_distances = np.minimum(distances, self.num_patches - distances)
        
        return patches[circular_distances <= self.h_interaction_range]

    def _select_model_agent_info(self, focal_agent_idx, neighbor_patches_indices):
        """Selecciona un agente modelo del vecindario"""
        potential_indices = []
        
        for p_idx in neighbor_patches_indices:
            if 0 <= p_idx < self.num_patches:
                patch_agents = np.where(self.agent_locations == p_idx)[0]
                potential_indices.extend([idx for idx in patch_agents if idx != focal_agent_idx])
        
        if not potential_indices:
            return None, -1.0, -1
        
        unique_indices = np.array(list(set(potential_indices)))
        num_to_sample = max(1, int(np.ceil(len(unique_indices) * self.sample_proportion_k)))
        
        sampled_indices = np.random.choice(
            unique_indices, 
            size=min(num_to_sample, len(unique_indices)), 
            replace=False
        )
        
        model_idx = sampled_indices[np.argmax(self.agent_fitness_values[sampled_indices])]
        
        return model_idx, self.agent_fitness_values[model_idx], self.agent_locations[model_idx]

    def _find_best_empty_or_low_pop_patch_nearby(self, focal_agent_patch_idx):
        """Encuentra el mejor parche vacío o de baja población cercano"""
        neighbor_patches = self._get_neighbors_indices(focal_agent_patch_idx)
        
        if len(neighbor_patches) == 0:
            return None

        fitness_vals = np.zeros(len(neighbor_patches))
        
        for i, p_idx in enumerate(neighbor_patches):
            if not (0 <= p_idx < self.num_patches): 
                fitness_vals[i] = -np.inf  # FIX: Usar -inf en lugar de -1
                continue
            
            std_dev = np.sqrt(self.payoff_variance) if self.payoff_variance > 0 else 0
            demand = max(0, np.random.normal(self.basic_fitness, std_dev))  # FIX: Evitar demanda negativa
            fitness_vals[i] = max(0, min(demand, self.patch_resources[p_idx]))

        # Priorizar parches vacíos
        empty_neighbors = neighbor_patches[self.population_by_patch[neighbor_patches] == 0]
        
        if len(empty_neighbors) > 0:
            mask = np.isin(neighbor_patches, empty_neighbors)
            valid_fitness = fitness_vals[mask]
            
            if len(valid_fitness) > 0 and np.max(valid_fitness) > -np.inf:
                best_idx = np.where(mask)[0][np.argmax(valid_fitness)]
                return neighbor_patches[best_idx]
        
        return None

    def _agent_movement_decision(self):
        """Implementa las reglas de decisión de movimiento de agentes"""
        if len(self.agent_locations) == 0:
            return
        
        new_locations = np.copy(self.agent_locations)
        shuffled_indices = np.random.permutation(len(self.agent_locations))

        for focal_idx in shuffled_indices:
            phi_i = self.agent_fitness_values[focal_idx]
            g_i_loc = self.agent_locations[focal_idx]
            
            if not (0 <= g_i_loc < self.num_patches):
                continue
            
            g_i_size = self.population_by_patch[g_i_loc]
            
            # Seleccionar agente modelo
            _, phi_w, g_w_loc = self._select_model_agent_info(
                focal_idx, 
                self._get_neighbors_indices(g_i_loc)
            )
            
            g_w_size = self.population_by_patch[g_w_loc] if 0 <= g_w_loc < self.num_patches else 0
            
            dest = g_i_loc
            fission_cond = phi_i <= self.basic_fitness - self.threshold_c
            migration_cond = (phi_w > self.basic_fitness - self.threshold_c and 
                            (phi_i <= phi_w - self.threshold_c or fission_cond))

            # Aplicar reglas de decisión
            if g_i_size > 1 and g_w_loc != -1 and g_w_size > 1:
                if fission_cond and (phi_w <= self.basic_fitness - self.threshold_c or phi_i >= phi_w):
                    fission_target = self._find_best_empty_or_low_pop_patch_nearby(g_i_loc)
                    if fission_target is not None:
                        dest = fission_target
                elif migration_cond:
                    dest = g_w_loc
                    
            elif g_i_size > 1 and (g_w_loc == -1 or g_w_size == 1):
                if fission_cond or (phi_w != -1 and phi_i < phi_w - self.threshold_c):
                    fission_target = self._find_best_empty_or_low_pop_patch_nearby(g_i_loc)
                    if fission_target is not None:
                        dest = fission_target
                        
            elif g_i_size == 1 and g_w_loc != -1 and g_w_size > 1:
                if phi_w != -1 and phi_i <= phi_w - self.threshold_c:
                    dest = g_w_loc
                    
            elif g_i_size == 1 and (g_w_loc == -1 or g_w_size == 1):
                if phi_i < self.basic_fitness and (g_w_loc == -1 or self.basic_fitness > phi_w):
                    fission_target = self._find_best_empty_or_low_pop_patch_nearby(g_i_loc)
                    if fission_target is not None:
                        dest = fission_target
            
            new_locations[focal_idx] = dest
        
        self.agent_locations = new_locations

    def _reproduction_and_death(self):
        """Maneja reproducción y muerte de agentes"""
        if len(self.agent_locations) == 0:
            return
        
        num_agents = len(self.agent_locations)
        
        if len(self.agent_fitness_values) != num_agents:
            self.agent_fitness_values = self._calculate_fitness_per_agent_in_patches()
            if len(self.agent_fitness_values) != num_agents:
                return
        
        # Reproducción
        if self.basic_fitness > 1e-9:
            repro_rates = np.clip(
                self.repro_rate * self.agent_fitness_values / self.basic_fitness, 
                0, 1
            )
        else:
            repro_rates = np.zeros(num_agents)
        
        newborns = []
        for i, rate in enumerate(repro_rates):
            if np.random.random() < rate:
                location = self.agent_locations[i]
                if 0 <= location < self.num_patches:
                    newborns.append(location)
        
        # Muerte
        death_exponents = np.clip(
            self.agent_fitness_values * self.death_param1 - self.death_param2, 
            -700, 700
        )
        death_probs = 1 / (1 + np.exp(death_exponents))
        survivors_mask = np.random.random(num_agents) > death_probs
        
        # Actualizar población
        self.agent_locations = np.concatenate((
            self.agent_locations[survivors_mask], 
            newborns
        )).astype(int)
        
        self.agent_fitness_values = np.zeros(len(self.agent_locations))

    def _record_history(self):
        """Registra el estado actual de la simulación"""
        self.history.append({
            'num_agents': len(self.agent_locations), 
            'populations': self.population_by_patch.copy()
        })
        self.patch_history.append(self.population_by_patch.copy())

    def run(self, total_steps_to_run=None):
        """Ejecuta la simulación completa"""
        if total_steps_to_run is None:
            total_steps_to_run = self.total_steps
        
        for s_idx in range(total_steps_to_run):
            if len(self.agent_locations) == 0 and s_idx > 0:
                # Población extinta: llenar resto con historia vacía
                for _ in range(total_steps_to_run - s_idx):
                    self._record_history()
                break
            
            self.step(s_idx)
        
        return self.history, self.patch_history

    def calculate_A_coefficient(self, population_counts):
        """Calcula el coeficiente A (medida de desigualdad poblacional)"""
        settled_pops = population_counts[population_counts > 0]
        
        if len(settled_pops) < 5:
            return np.nan
        
        n = len(settled_pops)
        s_total = np.sum(settled_pops)
        
        if s_total <= 1e-9:
            return np.nan
        
        ranks = np.arange(1, n + 1)
        p_obs = np.cumsum(np.sort(settled_pops)[::-1]) / s_total
        
        h_n = np.sum(1.0 / ranks)
        if h_n == 0:
            return np.nan
        
        p_zipf = np.cumsum((1.0 / ranks) / h_n)
        x_lorenz = np.concatenate(([0], ranks / n))
        
        try:
            area_obs = np.trapz(np.concatenate(([0], p_obs)), x_lorenz)
            area_zipf = np.trapz(np.concatenate(([0], p_zipf)), x_lorenz)
            
            denom = 0.5 - area_zipf
            if np.abs(denom) < 1e-9:
                return np.nan
            
            return np.clip((area_obs - area_zipf) / denom, -1.0, 1.0)
        except Exception:
            return np.nan


# =============================================================================
# 2. FUNCIONES DE APOYO
# =============================================================================

def run_single_simulation(params, burn_in):
    """Ejecuta una simulación individual y retorna pares A(t) vs A(t+1)"""
    try:
        model = SettlementModel(**params)
        _, patch_history = model.run()
        
        if len(patch_history) < model.total_steps:
            return []
        
        a_coeffs = [
            model.calculate_A_coefficient(patch_history[t]) 
            for t in range(burn_in, model.total_steps)
        ]
        
        valid_a_coeffs = [a for a in a_coeffs if not np.isnan(a)]
        
        if len(valid_a_coeffs) > 1:
            return list(zip(valid_a_coeffs[:-1], valid_a_coeffs[1:]))
        else:
            return []
            
    except Exception as e:
        print("Error en simulación: {e}")
        return []


def plot_multi_scenario_results(results_df, z_val, v_spatial_val, start_year, end_year):
    """Genera gráfico de múltiples escenarios"""
    h_ranges = sorted(results_df['h'].unique())
    k_props = sorted(results_df['k'].unique())
    
    fig, axes = plt.subplots(
        len(h_ranges), len(k_props), 
        figsize=(6 * len(k_props), 6 * len(h_ranges)),
        sharex=True, sharey=True, squeeze=False
    )
    
    title = (f"Datos Titicaca ({start_year}-{end_year} DC)\n"
             f"Heterogeneidad Espacial: {v_spatial_val}%, Freq. Decisión z: {z_val}")
    fig.suptitle(title, fontsize=20, y=1.0)

    for r_idx, h_val in enumerate(h_ranges):
        for c_idx, k_val in enumerate(k_props):
            ax = axes[r_idx, c_idx]
            subset_df = results_df[(results_df['h'] == h_val) & (results_df['k'] == k_val)]
            
            all_a_pairs = []
            if not subset_df.empty:
                for pairs_list in subset_df['A_pairs']:
                    all_a_pairs.extend(pairs_list)

            if all_a_pairs:
                a_t, a_t1 = zip(*all_a_pairs)
                ax.hexbin(a_t, a_t1, gridsize=30, cmap='Greys', mincnt=1, 
                         extent=(-1, 1, -1, 1), rasterized=True)
            
            ax.plot([-1, 1], [-1, 1], 'k--', alpha=0.4, lw=1.2)
            ax.axhline(0, ls=':', lw=1, color='dimgray')
            ax.axvline(0, ls=':', lw=1, color='dimgray')
            ax.set_xlim(-1, 1)
            ax.set_ylim(-1, 1)
            ax.tick_params(labelsize=12)
            ax.set_aspect('equal', 'box')

            if c_idx == 0:
                ax.set_ylabel(f'h = {h_val}', fontsize=16)
            if r_idx == 0:
                ax.set_title(f'k = {k_val}', fontsize=16)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    # Guardar
    home_dir = os.path.expanduser('~')
    output_directory = os.path.join(home_dir, "Nico_Aguila_tesisI", "figuras_output_multi")
    os.makedirs(output_directory, exist_ok=True)
    
    filename = f"Titicaca_z{z_val}_vSpatial{v_spatial_val}.png"
    save_path = os.path.join(output_directory, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(" Gráfico guardado: {filename}")
    plt.close(fig)


# =============================================================================
# 3. BLOQUE PRINCIPAL
# =============================================================================
if __name__ == '__main__':
    # ============================================================================
    # CONFIGURACIÓN MANUAL: Elegir el período de 100 años a analizar
    # ============================================================================
    START_YEAR = 800    # Cambiar aquí el año inicial
    END_YEAR = 900      # Cambiar aquí el año final
    TOTAL_STEPS = 100   # Número de pasos de simulación
    # ============================================================================
    
    common_params = {
        'num_patches': 100,
        'num_agents': 100,
        'basic_fitness': 10,
        'cooperation_benefit': 0.5,
        'payoff_variance': 1,
        'repro_rate': 0.05,
        'death_param1': 1.2,
        'death_param2': 5,
        'threshold_c': 3,
        'K_lo': 10,
        'K_hi': 400,
        'climate_file': 'titicaca_precip_estimate.csv',
        'start_year': START_YEAR,
        'end_year': END_YEAR,
        'total_steps': TOTAL_STEPS
    }
    
    # Espacio de parámetros
    h_ranges = [1, 3, 100]           # Varía en FILAS del gráfico
    v_spatial_stds = [9, 16, 37]     # Varía en COLUMNAS del gráfico
    k_props = [1e-7, 0.5, 1.0]       # Genera gráficos separados
    z_fixed_list = [0.1, 0.5, 1.0]   # Genera gráficos separados
    
    num_runs_per_config = 50
    burn_in = 10

    print(f"\n{'='*80}")
    print(f"EXPLORACIÓN MULTI-ESCENARIO CON DATOS PALEOCLIMÁTICOS")
    print(f"{'='*80}")
    print(f"Período: {START_YEAR}-{END_YEAR} DC ({END_YEAR - START_YEAR} años)")
    print(f"Gráficos a generar: {len(k_props) * len(z_fixed_list)} (combinaciones k × z)")
    print(f"Configuraciones por gráfico: {len(h_ranges) * len(v_spatial_stds)} (matriz h × v)")
    print(f"Simulaciones por configuración: {num_runs_per_config}")
    print(f"Total de simulaciones: {len(h_ranges) * len(v_spatial_stds) * num_runs_per_config * len(k_props) * len(z_fixed_list)}")
    
    total_graphs = len(k_props) * len(z_fixed_list)
    current_graph = 0
    
    # Cada combinación de k y z genera UN gráfico
    for k_val in k_props:
        for z_val in z_fixed_list:
            current_graph += 1
            k_str = f"{k_val:.0e}" if k_val < 0.001 else f"{k_val}"
            print(f"\n{'='*80}")
            print(f"[Gráfico {current_graph}/{total_graphs}] k={k_str}, z={z_val}")
            print(f"{'='*80}")
            
            # Preparar trabajos: todas las combinaciones h × v para este k y z
            jobs = []
            for h_val in h_ranges:
                for v_val in v_spatial_stds:
                    for _ in range(num_runs_per_config):
                        p = common_params.copy()
                        p['h_interaction_range'] = h_val
                        p['v_spatial_std'] = v_val
                        p['sample_proportion_k'] = k_val
                        p['decision_frequency_z'] = z_val
                        jobs.append(p)
            
            # Ejecutar en paralelo
            print(f"  → Ejecutando {len(jobs)} simulaciones...")
            results = Parallel(n_jobs=-1)(
                delayed(run_single_simulation)(p, burn_in) 
                for p in tqdm(jobs, desc="Simulando", leave=False)
            )
            
            # Procesar resultados
            processed_data = []
            for p, res in zip(jobs, results):
                processed_data.append({
                    'h': p['h_interaction_range'],
                    'v': p['v_spatial_std'],
                    'A_pairs': res
                })
            
            df_results = pd.DataFrame(processed_data)
            df_agg = df_results.groupby(['h', 'v'])['A_pairs'].sum().reset_index()
            
            # Generar gráfico para esta combinación k × z
            plot_multi_scenario_results(df_agg, z_val, k_val, START_YEAR, END_YEAR)

    print(f"\n{'='*80}")
    print("TODO COMPLETADO EXITOSAMENTE")
    print(f"{'='*80}\n")