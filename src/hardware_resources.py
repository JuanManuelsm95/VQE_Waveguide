"""Ordinary sampler submission accounting and explicit incrementer circuits."""
from qiskit import QuantumCircuit,transpile


class CountingSampler:
    def __init__(self,sampler):self.inner=sampler;self.records=[];self.role='objective'
    def __getattr__(self,name):return getattr(self.inner,name)
    def run(self,pubs,*,shots=None):
        pubs=list(pubs);job=self.inner.run(pubs,shots=shots)
        counts=[]
        for pub in pubs:
            own=pub[2] if isinstance(pub,tuple) and len(pub)>=3 else getattr(pub,'shots',None)
            counts.append(int(own if own is not None else shots if shots is not None else self.inner.default_shots))
        self.records.append(dict(role=self.role,circuits=len(pubs),shots=sum(counts),per_circuit=counts))
        return job
    def summary(self):
        roles={}
        for r in self.records:
            target=roles.setdefault(r['role'],dict(jobs=0,circuits=0,shots=0))
            for key,value in [('jobs',1),('circuits',r['circuits']),('shots',r['shots'])]:target[key]+=value
        return dict(submitted_jobs=len(self.records),submitted_circuits=sum(r['circuits'] for r in self.records),
                    submitted_shots=sum(r['shots'] for r in self.records),roles=roles)


def append_incrementer(circuit,qubits):
    """Exact modular +1, LSB-first register, with no dense unitary instruction."""
    qubits=list(qubits)
    if not qubits:raise ValueError('Empty register.')
    for i in range(len(qubits)-1,0,-1):
        if i==1:circuit.cx(qubits[0],qubits[i])
        else:circuit.mcx(qubits[:i],qubits[i])
    circuit.x(qubits[0]);return circuit


def compiled_resources(circuit,*,coupling_map=None):
    compiled=transpile(circuit,basis_gates=['rz','sx','x','cx'],coupling_map=coupling_map,
                       optimization_level=1,seed_transpiler=0)
    ops=dict(compiled.count_ops())
    return dict(qubits=compiled.num_qubits,depth=compiled.depth(),cx=ops.get('cx',0),operations=ops,
                connectivity='all_to_all' if coupling_map is None else 'supplied',basis_gates=['rz','sx','x','cx'])
