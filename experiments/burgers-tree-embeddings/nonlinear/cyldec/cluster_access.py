"""Optional per-command routing to a verified member of the login DNS pool.

Set CY_LOGIN_IP only after a read-only health check. The original SSH alias,
authentication and hostname key verification remain in use. No SSH config is
written, and calls unrelated to that alias are unchanged.
"""
import os,socket,subprocess,shlex

def enable():
    address=os.environ.get('CY_LOGIN_IP')
    if not address:return False
    original_run=subprocess.run
    result=original_run(['ssh','-G','tufts-login'],capture_output=True,text=True,check=True)
    config=dict(line.split(' ',1) for line in result.stdout.splitlines() if ' ' in line)
    hostname=config['hostname'];port=int(config['port'])
    members={value[4][0] for value in socket.getaddrinfo(hostname,port,socket.AF_INET,socket.SOCK_STREAM)}
    assert address in members,('Login override is outside the current alias DNS pool',address)
    options=['-o','Hostname='+address,'-o','HostKeyAlias='+hostname,
             '-o','BatchMode=yes','-o','ControlPath=none','-o','ConnectTimeout=15']
    def routed_run(args,*positional,**keywords):
        if isinstance(args,(list,tuple)) and args:
            args=list(args)
            remote=any(isinstance(v,str) and v.startswith('tufts-login:') for v in args[1:])
            if args[0]=='ssh' and 'tufts-login' in args[1:] or args[0]=='scp' and remote:
                args=[args[0],*options,*args[1:]]
            elif args[0]=='rsync' and remote:
                assert '-e' not in args and '--rsh' not in args,'Preserve an explicit remote shell'
                args=[args[0],'-e',shlex.join(['ssh',*options]),*args[1:]]
        return original_run(args,*positional,**keywords)
    subprocess.run=routed_run
    return True
