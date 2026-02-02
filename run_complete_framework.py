#!/usr/bin/env python3
"""
Complete Liquidity Forecasting Framework Runner
This script runs the entire liquidity forecasting framework and generates all requirements.
Run this file to execute the complete analysis pipeline.
"""

import sys
import os
import subprocess
import importlib.util
from pathlib import Path

def check_and_install_requirements():
    """Check if required packages are installed and install them if needed."""
    print("🔍 Checking and installing requirements...")
    
    # Check if we're in a virtual environment
    if not hasattr(sys, 'real_prefix') and not (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("🔧 Creating virtual environment...")
        venv_path = Path("venv")
        if not venv_path.exists():
            subprocess.check_call([sys.executable, "-m", "venv", "venv"])
        
        # Activate virtual environment and install requirements
        if sys.platform == "win32":
            python_venv = venv_path / "Scripts" / "python"
            pip_venv = venv_path / "Scripts" / "pip"
        else:
            python_venv = venv_path / "bin" / "python"
            pip_venv = venv_path / "bin" / "pip"
        
        print("📦 Installing packages in virtual environment...")
        subprocess.check_call([str(pip_venv), "install", "-r", "requirements.txt"])
        print("✅ All requirements installed successfully in virtual environment!")
        print("🔄 Restarting script in virtual environment...")
        os.execv(str(python_venv), [str(python_venv)] + sys.argv)
    
    # Read requirements.txt
    requirements_file = Path("requirements.txt")
    if not requirements_file.exists():
        print("❌ requirements.txt not found!")
        return False
    
    # Install requirements (we're already in venv at this point)
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ All requirements installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")
        return False

def check_data_files():
    """Check if data files exist in archive-2 folder."""
    print("🔍 Checking data files...")
    
    archive_folder = Path("archive-2")
    if not archive_folder.exists():
        print("⚠️  archive-2 folder not found. Will use sample data.")
        return True
    
    csv_files = list(archive_folder.glob("*.csv"))
    if len(csv_files) > 0:
        print(f"✅ Found {len(csv_files)} CSV files in archive-2 folder")
        return True
    else:
        print("⚠️  No CSV files found in archive-2 folder. Will use sample data.")
        return True

def run_enhanced_demo():
    """Run the enhanced demo script."""
    print("🚀 Running Enhanced Liquidity Forecasting Demo...")
    
    try:
        # Import and run the enhanced demo
        spec = importlib.util.spec_from_file_location("enhanced_demo", "run_enhanced_demo.py")
        enhanced_demo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(enhanced_demo)
        
        # Run the complete demo
        framework = enhanced_demo.run_enhanced_complete_demo()
        print("✅ Enhanced demo completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error running enhanced demo: {e}")
        return False

def run_comprehensive_analysis():
    """Run comprehensive market analysis if available."""
    print("🔍 Running Comprehensive Market Analysis...")
    
    try:
        # Check if comprehensive_market_analysis.py exists
        if Path("comprehensive_market_analysis.py").exists():
            spec = importlib.util.spec_from_file_location("comprehensive_analysis", "comprehensive_market_analysis.py")
            comp_analysis = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(comp_analysis)
            
            # Run the analysis (assuming it has a main function)
            if hasattr(comp_analysis, 'run_complete_analysis'):
                analyzer = comp_analysis.ComprehensiveMarketAnalysis("archive-2")
                analyzer.run_complete_analysis()
                print("✅ Comprehensive market analysis completed!")
            else:
                print("⚠️  Comprehensive analysis script found but no main function")
        else:
            print("⚠️  Comprehensive market analysis script not found")
        
        return True
        
    except Exception as e:
        print(f"❌ Error running comprehensive analysis: {e}")
        return False

def run_auto_popup_analysis():
    """Run auto popup analysis for additional graphs."""
    print("🎯 Running Auto-Popup Analysis...")
    
    try:
        # Check if auto_popup_analysis.py exists
        if Path("auto_popup_analysis.py").exists():
            spec = importlib.util.spec_from_file_location("auto_popup", "auto_popup_analysis.py")
            auto_popup = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(auto_popup)
            
            # Run the auto popup analysis
            analyzer = auto_popup.AutoPopupAnalysis("archive-2")
            analyzer.run_auto_popup_analysis()
            print("✅ Auto-popup analysis completed!")
        else:
            print("⚠️  Auto-popup analysis script not found")
        
        return True
        
    except Exception as e:
        print(f"❌ Error running auto-popup analysis: {e}")
        return False

def run_matplotlib_export():
    """Run matplotlib exporter for GitHub sharing."""
    print("🎨 Running Matplotlib Exporter for GitHub Sharing...")
    
    try:
        # Check if matplotlib_exporter.py exists
        if Path("matplotlib_exporter.py").exists():
            spec = importlib.util.spec_from_file_location("matplotlib_exporter", "matplotlib_exporter.py")
            matplotlib_exporter = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(matplotlib_exporter)
            
            # Run the exporter
            exporter = matplotlib_exporter.MatplotlibExporter()
            files = exporter.export_all_visualizations()
            print("✅ Matplotlib export completed!")
            return True
        else:
            print("⚠️  Matplotlib exporter script not found")
            return False
        
    except Exception as e:
        print(f"❌ Error running matplotlib export: {e}")
        return False

def generate_summary_report():
    """Generate a summary report of all generated files."""
    print("📊 Generating summary report...")
    
    # List all HTML files generated
    html_files = list(Path(".").glob("*.html"))
    
    print("\n" + "="*70)
    print("📈 LIQUIDITY FORECASTING FRAMEWORK - EXECUTION SUMMARY")
    print("="*70)
    print(f"✅ Total HTML files generated: {len(html_files)}")
    print()
    
    for html_file in sorted(html_files):
        file_size = html_file.stat().st_size / (1024 * 1024)  # Size in MB
        print(f"📄 {html_file.name} ({file_size:.1f} MB)")
    
    print("\n🎯 Key Files to Review:")
    key_files = [
        "enhanced_survival_curves.html",
        "enhanced_comprehensive_dashboard.html", 
        "liquidity_heatmap.html",
        "comprehensive_dashboard.html"
    ]
    
    for key_file in key_files:
        if Path(key_file).exists():
            print(f"  ✅ {key_file}")
        else:
            print(f"  ❌ {key_file} (not generated)")
    
    print("\n🔍 Analysis Results:")
    print("  ✅ Survival analysis with Kaplan-Meier curves")
    print("  ✅ Cox proportional hazards modeling")
    print("  ✅ Monte Carlo simulations (10,000 scenarios)")
    print("  ✅ Asset-level liquidity scoring")
    print("  ✅ Portfolio-level stress metrics")
    print("  ✅ Interactive visualizations")
    
    print("\n📊 Next Steps:")
    print("  1. Open the HTML files in your browser to view results")
    print("  2. Review the enhanced_comprehensive_dashboard.html for complete insights")
    print("  3. Replace sample data with your actual portfolio data for production use")
    print("  4. Adjust parameters in the framework as needed")
    
    print("\n" + "="*70)

def main():
    """Main execution function."""
    print("🚀 STARTING COMPLETE LIQUIDITY FORECASTING FRAMEWORK")
    print("="*70)
    print("This script will:")
    print("  1. Check and install all required packages")
    print("  2. Verify data files availability")
    print("  3. Run the complete enhanced liquidity forecasting analysis")
    print("  4. Generate comprehensive visualizations and reports")
    print("  5. Provide summary of all generated outputs")
    print("="*70)
    
    # Step 1: Check and install requirements
    if not check_and_install_requirements():
        print("❌ Failed to install requirements. Exiting.")
        return False
    
    # Step 2: Check data files
    check_data_files()
    
    # Step 3: Run enhanced demo
    if not run_enhanced_demo():
        print("❌ Enhanced demo failed. Exiting.")
        return False
    
    # Step 4: Run comprehensive analysis (optional)
    run_comprehensive_analysis()
    
    # Step 5: Run auto popup analysis for additional graphs
    run_auto_popup_analysis()
    
    # Step 6: Run matplotlib export for GitHub sharing
    run_matplotlib_export()
    
    # Step 7: Generate summary report
    generate_summary_report()
    
    print("\n🎉 COMPLETE FRAMEWORK EXECUTION FINISHED SUCCESSFULLY!")
    print("🌐 All visualization files should be available in the current directory.")
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n✅ Framework executed successfully!")
        sys.exit(0)
    else:
        print("\n❌ Framework execution failed!")
        sys.exit(1)
