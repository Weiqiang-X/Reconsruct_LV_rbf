import pandas as pd
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk
import os

def save_csv_and_vtp(data_dict, output_dir, filename_base, coord_cols=('Points:0', 'Points:1', 'Points:2'), verbose=True):
    """
    Save results as both CSV and VTP formats in the same directory.
    
    Args:
        data_dict: Dictionary with column names as keys and data arrays as values
        output_dir: Output directory path
        filename_base: Base filename (without extension)
        coord_cols: Tuple of column names for coordinates
        verbose: Whether to print progress information
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Save CSV
    csv_path = os.path.join(output_dir, f"{filename_base}.csv")
    df = pd.DataFrame(data_dict)
    df.to_csv(csv_path, index=False)
    
    if verbose:
        print(f"[info] Saved CSV: {csv_path}")
    
    # Save VTP
    vtp_path = os.path.join(output_dir, f"{filename_base}.vtp")
    success = convert_dict_to_vtp(data_dict, vtp_path, coord_cols=coord_cols, verbose=verbose)
    
    if success and verbose:
        print(f"[info] Saved VTP: {vtp_path}")
    
    return success

def convert_dict_to_vtp(data_dict, output_file, coord_cols=('Points:0', 'Points:1', 'Points:2'), verbose=True):
    """
    Convert data dictionary directly to VTP format.
    
    Args:
        data_dict: Dictionary with column names as keys and data arrays as values
        output_file: Path to output VTP file
        coord_cols: Tuple of column names for coordinates
        verbose: Whether to print progress information
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        if verbose:
            print(f"[info] Converting data to VTP: {output_file}")
        
        # Check if coordinate columns exist
        missing_coords = [col for col in coord_cols if col not in data_dict]
        if missing_coords:
            print(f"[error] Missing coordinate columns: {missing_coords}")
            return False
        
        # Extract coordinates
        points = np.column_stack([data_dict[col] for col in coord_cols]).astype(np.float64)
        
        if verbose:
            print(f"[info] Points shape: {points.shape}")
            print(f"[info] Coordinate ranges:")
            for i, col in enumerate(coord_cols):
                print(f"  {col}: {points[:, i].min():.6f} to {points[:, i].max():.6f}")
        
        # Create VTK points
        vtk_points = vtk.vtkPoints()
        vtk_points.SetData(numpy_to_vtk(points))
        
        # Create polydata
        polydata = vtk.vtkPolyData()
        polydata.SetPoints(vtk_points)
        
        # Create vertices for point cloud
        vertices = vtk.vtkCellArray()
        for i in range(len(points)):
            vertices.InsertNextCell(1, [i])
        polydata.SetVerts(vertices)
        
        # Add feature data (all columns except coordinates)
        feature_cols = [col for col in data_dict.keys() if col not in coord_cols]
        
        if verbose:
            print(f"[info] Feature columns: {feature_cols}")
        
        for col in feature_cols:
            # Get data and convert to float
            data = np.asarray(data_dict[col], dtype=np.float64)
            
            # Skip columns with all NaN values
            if np.all(np.isnan(data)):
                if verbose:
                    print(f"[warn] Skipping column '{col}' (all NaN)")
                continue
            
            # Create VTK array
            vtk_array = numpy_to_vtk(data)
            vtk_array.SetName(col)
            
            # Add to point data
            polydata.GetPointData().AddArray(vtk_array)
            
            if verbose:
                print(f"[info] Added feature '{col}': range {np.nanmin(data):.6e} to {np.nanmax(data):.6e}")
        
        # Create output directory if needed
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        # Write VTP file
        writer = vtk.vtkXMLPolyDataWriter()
        writer.SetFileName(output_file)
        writer.SetInputData(polydata)
        writer.Write()
        
        if verbose:
            print(f"[info] Successfully wrote VTP file: {output_file}")
            print(f"[info] Number of points: {polydata.GetNumberOfPoints()}")
            print(f"[info] Number of point data arrays: {polydata.GetPointData().GetNumberOfArrays()}")
        
        return True
        
    except Exception as e:
        print(f"[error] Failed to convert data to VTP: {e}")
        import traceback
        traceback.print_exc()
        return False
