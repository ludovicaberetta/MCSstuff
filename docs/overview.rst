Schematic of the library
========================

The figure shows the typical flow of an analysis; below, the functions of ``MyLib.py`` are listed
**section by section** (the same sections as in the file) with the first line of their description.
Click on a name to open the full documentation (arguments and return value) in the reference.
The graphs of which function calls which are in :doc:`callgraphs`.

.. image:: _static/pipeline.png
   :width: 100%
   :alt: Flow of the analysis and sections of MyLib.py

.. currentmodule:: lib.MyLib

1. Functions for the pre-processing
-----------------------------------

.. autosummary::

   load_data
   conversion
   assign_scoring_surface
   build_sequential_particles
   beam_parameters
   get_clean_data
   calculate_variations
   reconstruct_optics_from_full_covariance

2. Helpers fot the histograms construction
------------------------------------------

.. autosummary::

   make_auto_binning_from_dataframe
   histogram_from_data
   histogram_from_df

3. Fit functions
----------------

.. autosummary::

   gaussian_model_counts
   gaussian_model
   gaussian_curve
   langau_curve
   mask_theta
   theta_model
   fit_theta
   triangular_symmetric_curve
   get_histogram_and_fit
   energy_fit_function_for_surface
   energy_fit_function_for_surface_diff

4. Helpers for the 3D plots and Twiss parameters analysis
---------------------------------------------------------

.. autosummary::

   compute_kde_surface
   twiss_ellipse_residuals
   fit_twiss_snyder_global
   contour_area
   twiss_from_phase_space_data
   apply_twiss_ellipse_mask
   twiss_statistics_after_ellipse_cut

5. Functions for 1D, 2D and 3D plots
------------------------------------

.. autosummary::

   histogram_limits_for_surface
   plot_histograms_surface
   build_histogram_frames
   show_surface_plots_slider
   get_density_colors
   set_zoom_limits
   plot_distribution
   build_distribution_frames
   show_distribution_slider
   build_phase_space_3d_plotly
   show_phase_space_3d_plotly_slider
   plot_evolution_fit
   twiss_from_different_cuts
   plot_one_surface_twiss_evolution
   build_twiss_fit_frames
   plot_evolution_twiss_fit
   plot_comparison_twiss_parameters
   plot_comparison
   twiss_ellipse_points
   get_twiss_level_result
   plot_twiss_ellipse_comparison
   build_twiss_ellipse_comparison_frames
   show_twiss_ellipse_comparison_slider

7. Functions for cuts
---------------------

.. autosummary::

   estimate_center_cov
   ellipse_cut
   independent_attribute_populations
   apply_dataset_cleaning_cut
   percentile_cut

8. Functions for surfaces analysis
----------------------------------

.. autosummary::

   analyze_surface_masked
   analyze_surface_orig
   analyze_surface_filt

9. Functions for full dataset analysis
--------------------------------------

.. autosummary::

   analyze_dataset
   generate_comparison_dataframe
   compute_all_stats

10. Helpers for mathematical methods
------------------------------------

.. autosummary::

   normalize_pdf
   sigma_from_pdf_norm
   measure_sigma
   fit_sigma_from_sampled_pdf
   build_air_segments
   gaussian_pdf_or_delta
   distributed_scattering_moments
   subdivide_air_segments
   build_measured_space_pdfs
   build_thin_scatterers
   build_distributed_segment_from_total_sigma

11. Helpers specific for deconvolution
--------------------------------------

.. autosummary::

   wiener_deconvolution_fixed_lambda
   reconvolve_same_grid
   run_wiener_synthetic_test
   validate_deconvolution_inputs
   relative_forward_error
   relative_curvature_penalty
   deconvolution_forward_objective
   find_optimal_lambda_forward
   clean_data

12. Mathematical methods
------------------------

.. autosummary::

   deconvolve_wiener
   deconvolutionFinal_with_air
   sumQuadProp_with_air
   ConvFinal_with_air
   state_space_propagation_with_air
   diffQuad_prop_with_air
   state_space_diffquad_prop_with_air

13. Functions for WET analysis
------------------------------

.. autosummary::

   mean_energy_loss
   mean_energy_loss_at_surface
   calc_equivalent_x

14. Helpers for the final runs
------------------------------

.. autosummary::

   run_analysis
   run_air_methods
   run_one_distributed_air_model
   run_analysis_with_air_unique_block
   run_analysis_with_air_small_components
   make_global_analysis_grid
   refine_uniform_grid
   run_air_methods_simulations
   run_analysis_simulations
   as_float_vector
   validate_geometry_plot_inputs
   twiss_drift_sigma
   scenario_label_for_plot
   plot_inverse_beam_geometry
   get_beam_preset
   default_scatterer_table
   scatterer_scenario_label
   render_beam_preset_selector
   render_scattering_sigma_comparison

15. Functions for the comparison of the methods
-----------------------------------------------

.. autosummary::

   plot_comparison_of_dataframes
   plot_final_comparison_all_methods
   twiss_reconstruct_or_invalid
   reconstruct_twiss_from_spatial_sigmas
   as_1d_finite_array
   theoretical_twiss_dict
   read_multilevel_column
   twiss_result_to_row
   build_emittance_reconstruction_comparison

16. Functions for export
------------------------

.. autosummary::

   fig_to_png_bytes
   build_scatterers_csv_export
   svp_column
   svp_methods
   svp_build_profile_figures
   svp_build_validation

17. Functions for intermediate energies analysis
------------------------------------------------

.. autosummary::

   validate_scatterer_table
   build_selected_scatterer_model
   build_models_for_both_planes
   configure_histogram_binning
   load_data_light
   make_auto_binning_from_dataframe_light
   histogram_from_df_light
   gaussian_model_light
   gaussian_curve_light
   langau_curve_light
   theta_model_light
   fit_theta_light
   triangular_symmetric_curve_light
   energy_fit_function_for_surface_diff_light
   apply_dataset_cleaning_cut_light
   run_whole_scatterers_only

18. Functions for histograms and fits of the bar of charge
----------------------------------------------------------

.. autosummary::

   bar_gaussian_pdf
   fit_bar_gaussian_histogram
   bar_fit_for_surface
   add_bar_metadata
   analyze_surface_orig_bar
   analyze_surface_filt_bar
   analyze_surface_masked_bar
   bar
   setup_dataset
   bar_source_covariance
   twiss_from_bar_covariance

19. Functions for CT
--------------------

.. autosummary::

   array
   library
   read_surface
   selection
   grid
   histograms
   reconvolve
   ct_prepare_projection_phases
   ct3_fit_profile
   ct3_select_lambda
   tomography
   frame
   align
   vector
   build_scattering_sigma_comparison
   ct_geometry
   ct_normalize
   ct_wiener
   ct_inverse_radon
   ct_validate_scatterer_table
   ct_scatterer_records
   ct_scattering_sigma
   ct_build_sigma_phase_table
   ct_plot_sigma_vs_phase

20. Run whole
-------------

.. autosummary::

   run_whole
   run_whole_simulations
   run_whole_bar_of_charge
   run_CT
   configure_histogram_binning
   load_data_light
   make_auto_binning_from_dataframe_light
   histogram_from_df_light
   gaussian_model_light
   gaussian_curve_light
   langau_curve_light
   theta_model_light
   fit_theta_light
   triangular_symmetric_curve_light
   energy_fit_function_for_surface_diff_light
   apply_dataset_cleaning_cut_light
   run_whole_scatterers_only
   run_whole_all_energies
