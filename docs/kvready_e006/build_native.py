"""Reuse existing native inputs and build the E006 Cache library on the CPU."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from common import ROOT, BASE, write_json


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--existing',required=True,type=Path)
    ap.add_argument('--jobs',type=int,default=4);a=ap.parse_args();source=a.existing.resolve()
    if source==ROOT or a.jobs<1:raise ValueError('Use an existing E004/E005 tree and positive CPU job count')
    def source_git(*args):return subprocess.check_output(['git','-C',str(source),*args],text=True).strip()
    native=[p for p in source_git('ls-files').splitlines() if Path(p).suffix.lower() in
            {'.c','.cc','.cpp','.h','.hpp','.cu','.cuh','.cmake'} or Path(p).name in {'CMakeLists.txt','setup.py','pyproject.toml'}]
    if source_git('diff',BASE,'--',*native):
        raise ValueError('Reuse native sources and build inputs matching the E005 baseline')
    build=ROOT/'build-e006'
    if build.is_symlink():raise ValueError('Use an E006-owned build directory')
    # The fresh worktree borrows pre-existing inputs; dependency downloads stay off.
    vendor=ROOT/'ucm/shared/vendor';dependencies={}
    for name in ('fmt','spdlog','pybind11','zlib'):
        candidates=[source/'ucm/shared/vendor'/name]+list(source.glob(f'build/**/_deps/{name}-src'))
        found=next((p.resolve() for p in candidates if (p/'CMakeLists.txt').is_file()),None)
        if found is None:raise ValueError(f'Locate the already-built {name} source under the existing tree')
        dest=vendor/name
        if dest.exists() and dest.resolve()!=found:raise ValueError(f'Use the existing E006 vendor location for {name}')
        if not dest.exists():dest.symlink_to(found,target_is_directory=True)
        dependencies[name]=str(found)
    libraries=[]
    for lib in (source/'ucm').rglob('*.so*'):
        if not lib.is_file():continue
        rel=lib.relative_to(source)
        if rel.as_posix()=='ucm/store/cache/libcachestore.so':continue
        target=ROOT/rel;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.resolve()!=lib.resolve():raise ValueError('Keep one recorded native reuse source: '+str(target))
        if not target.exists():target.symlink_to(lib.resolve())
        libraries.append(str(rel))
    required=['ucm/store/posix/libposixstore.so']
    if any(not (ROOT/r).exists() for r in required):raise ValueError('Reuse the existing Posix shared library')
    flags=['-DCMAKE_BUILD_TYPE=Release','-DDOWNLOAD_DEPENDENCE=OFF','-DBUILD_UCM_ASU=OFF',
          '-DBUILD_UCM_SPARSE=OFF','-DBUILD_UCM_DRAMPOOL=OFF','-DBUILD_UNIT_TESTS=OFF',
          '-DPYTHON_EXECUTABLE='+sys.executable]
    cpu=ROOT/'build-e006-cpu'
    if cpu.is_symlink():raise ValueError('Use an E006-owned CPU build directory')
    subprocess.run(['cmake','-S',str(ROOT/'docs/kvready_e006/native'),'-B',str(cpu)]+flags,check=True)
    subprocess.run(['cmake','--build',str(cpu),'--target','e006_completion_test','--parallel',str(a.jobs)],check=True)
    subprocess.run([str(cpu/'e006_completion_test')],check=True,timeout=15)
    args=['cmake','-S',str(ROOT),'-B',str(build),'-DRUNTIME_ENVIRONMENT=ascend']+flags
    subprocess.run(args,check=True)
    subprocess.run(['cmake','--build',str(build),'--target','cachestore','--parallel',str(a.jobs)],check=True)
    built=build/'ucm/store/cache/libcachestore.so';dst=ROOT/'ucm/store/cache/libcachestore.so'
    if dst.is_symlink():raise ValueError('Keep the E006 Cache output as an independent library')
    shutil.copy2(built,dst)
    from prepare import native_check
    native_check()
    write_json(build/'reuse.json',{'existing':str(source),'source_commit':source_git('rev-parse','HEAD'),
        'dependencies':dependencies,'libraries':libraries,'cache':str(dst),'cpu_completion':'passed'})
    print('NATIVE_READY cache_wait_backend=1')


if __name__=='__main__':main()
