"""guard for a run of foreign code: no network, no other programs, no registry, writes only below the given folders. An audit hook cannot be removed again."""
import os,sys
def on(folders,quiet=False):
    ok=tuple(os.path.normcase(os.path.abspath(f)) for f in folders)
    log=[]
    def low(p):
        if isinstance(p,int):return True
        if isinstance(p,bytes):p=os.fsdecode(p)
        q=os.path.normcase(os.path.abspath(p));return q.startswith(ok) or q.endswith((os.sep+'nul',)) or q in('nul','\\\\.\\nul')
    def stop(w):
        log.append(w)
        if not quiet:print('GUARD stopped',w,file=sys.stderr)
        raise PermissionError('guard: '+w)
    def hook(e,a):
        if e in('socket.connect','socket.getaddrinfo','socket.gethostbyname','socket.sendto','socket.bind','urllib.Request','ftplib.connect','smtplib.connect','http.client.connect'):stop(e+' '+str(a[1:] if e.startswith('socket.connect') else a)[:120])
        elif e in('subprocess.Popen','os.system','os.exec','os.posix_spawn','os.spawn','os.startfile','_winapi.CreateProcess','winreg.SetValue','winreg.CreateKey','winreg.DeleteKey','webbrowser.open'):stop(e+' '+str(a)[:160])
        elif e=='open':
            p,m,f=a
            if (isinstance(m,str) and set(m)&set('wax+')) or (m is None and isinstance(f,int) and f&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):
                if not low(p):stop('write '+str(p)[:160])
        elif e in('os.remove','os.rename','os.rmdir','os.mkdir','os.truncate','shutil.rmtree','shutil.move','shutil.copyfile'):
            q=[x for x in a if isinstance(x,(str,bytes))]
            if e=='shutil.copyfile':q=q[1:]
            if any(not low(x) for x in q):stop(e+' '+str(q)[:160])
    sys.addaudithook(hook);return log
