### OpenQAOA
### 
"""
Construct Pauli operators and Hamiltonians.
"""
from collections import Counter
from typing import List, Union, Tuple
from sympy import Symbol
import numpy as np
from scipy.sparse import kron as sparse_kron
from functools import reduce
from scipy.sparse import csr_matrix

Identity = np.array(([1, 0], [0, 1]), dtype=complex)
PauliX = np.array(([0, 1], [1, 0]), dtype=complex)
PauliY = np.array(([0, -1j], [1j, 0]), dtype=complex)
PauliZ = np.array(([1, 0], [0, -1]), dtype=complex)

PAULIS_SET = set("XYZI")

PAULI_MULT_RULES = {
    "XX": "I",
    "YY": "I",
    "ZZ": "I",
    "XY": "Z",
    "YX": "Z",
    "XZ": "Y",
    "ZX": "Y",
    "YZ": "X",
    "ZY": "X",
}
PAULI_MULT_RULES.update({f"I{op}": op for op in PAULIS_SET})
PAULI_MULT_RULES.update({f"{op}I": op for op in PAULIS_SET})

PAULI_MAPPERS = {
    "X": PauliX,
    "Y": PauliY,
    "Z": PauliZ,
    "I": Identity,
    "iX": 1j * PauliX,
    "iY": 1j * PauliY,
    "iZ": 1j * PauliZ,
    "-iX": -1j * PauliX,
    "-iY": -1j * PauliY,
    "-iZ": -1j * PauliZ,
}

PAULI_PHASE_MAPPERS = {
    "XX": 1,
    "YY": 1,
    "ZZ": 1,
    "XY": 1j,
    "ZX": 1j,
    "YZ": 1j,
    "ZY": -1j,
    "XZ": -1j,
    "YX": -1j,
    "X": 1,
    "Y": 1,
    "Z": 1,
    "I": 1,
}
PAULI_PHASE_MAPPERS.update({f"I{op}": 1 for op in PAULIS_SET})
PAULI_PHASE_MAPPERS.update({f"{op}I": 1 for op in PAULIS_SET})


class PauliOp:
    """
    Pauli operator class to handle Pauli operators.

    Attributes
    ----------
    qubit_indices: `Tuple[int]`
        Indices of each spin in the Pauli operators.

    pauli_str: `str`
        Names of each Pauli opeator acting on each spin.

    phase: `complex`
        Overall complex phase of the Pauli operators.

    is_trivial

    matrix
    """

    def __init__(self, pauli_str: str, qubit_indices: Tuple[int]):
        """
        Initialize the Pauli Operator object.

        Parameters
        ----------
        pauli_str: `str`
                The Pauli operator basis string.
        qubit_indices: `Tuple[int]`
                The qubits on which the Pauli operates.

        Attributes
        ----------
        pauli_str: `str`
                The Pauli operator basis string.
        qubit_indices: `Tuple[int]`
                The qubits on which the Pauli operates.
        phase: `complex`
                The phase of the Pauli operator.
        """
        # Ensure number of indices matches number of declared operator names
        assert len(pauli_str) == len(
            qubit_indices
        ), "Each Pauli operator must have a unique qubit index"

        # Simplify Pauli string if multiple operators act on the same qubit
        pauli_str, qubit_indices, phase = self._simplify(pauli_str, qubit_indices)

        # Sort indices and strings
        self.qubit_indices, self.pauli_str = self._sort_pauli_op(
            qubit_indices, pauli_str
        )

        # Store phase accumulated from simplification
        self.phase = phase

    def __hash__(self) -> int:
        return hash((self.qubit_indices, self.pauli_str, self.phase))

    @staticmethod
    def _sort_pauli_op(qubit_indices: Tuple[int], pauli_str: str):
        """
        Sort the Pauli Operator in increasing order of qubit indices.

        Parameters
        ----------
        qubit_indices: `Tuple[int]`
                The qubit indices of the Pauli Operator.
        pauli_str: `str`
                The Pauli Operator basis string.

        Returns
        -------
        sorted_qubit_indices: `Tuple[int]`
                The sorted qubit indices in increasing order.
        sorted_pauli_str: `str`
                The sorted Pauli Operator basis string.

        Examples
        --------
        >>> PauliOp('YZX',(3,1,2)) -> PauliOp('ZXY',(1,2,3)) with appropriate phase.
        """
        # Initialize sorted pauli string and indices
        sorted_pauli_str = ""
        sorted_qubit_indices = []

        # Sorting
        for index, string in sorted(zip(qubit_indices, pauli_str)):
            # Ensure string is a valid Pauli operator
            if string not in PAULIS_SET:
                raise ValueError(
                    f"{string} is not a valid Pauli. Please choose from the set {PAULIS_SET}"
                )

            # Store sorted indices and strings
            sorted_qubit_indices.append(index)
            sorted_pauli_str += string

        sorted_qubit_indices = tuple(sorted_qubit_indices)

        return sorted_qubit_indices, sorted_pauli_str

    @staticmethod
    def _simplify(pauli_str: str, qubit_indices: Tuple[int]):
        """
        Simplify the definition of Pauli Operator.

        Parameters
        ----------
        qubit_indices: `Tuple[int]`
                The qubit indices of the Pauli Operator.
        pauli_str: `str`
                The Pauli Operator basis string.

        Returns
        -------
        new_pauli_str: `str`
                The updated Pauli Operator basis string.
        new_qubit_indices: `Tuple[int]`
                The updated qubit indices in increasing order.

        Examples
        --------
        PauliOp('XZX',(3,2,2)) -> PauliOp('XY',(3,2)) with appropriate phase.
        """
        new_phase = 1

        qubit_reps = Counter(qubit_indices)

        # If no repetitions, do nothing
        if len(qubit_indices) == len(qubit_reps.values()):
            new_pauli_str = pauli_str
            new_qubit_indices = qubit_indices

        # If repetitions present, simplify operator
        else:
            # Extract spins with multiple operators
            repeating_indices = [index for index, rep in qubit_reps.items() if rep > 1]

            paulis_list_to_contract = []

            # Extract operators to be simpilfied
            for index in repeating_indices:
                paulis_list_to_contract.append(
                    [
                        pauli_str[i]
                        for i in range(len(qubit_indices))
                        if qubit_indices[i] == index
                    ]
                )

            # Simplify
            for paulis in paulis_list_to_contract:
                i = 0

                # Repeat until all operators have been simplified
                while len(paulis) > 1:
                    pauli_mult = paulis[i] + paulis[i + 1]
                    paulis[0] = PAULI_MULT_RULES[pauli_mult]
                    new_phase *= PAULI_PHASE_MAPPERS[pauli_mult]
                    paulis.pop(i + 1)

            # Store simplified strings and indices
            repeating_pauli_str = "".join(pauli[0] for pauli in paulis_list_to_contract)
            non_repeating_indices = [
                index for index, rep in qubit_reps.items() if rep == 1
            ]
            non_repeating_paulis = "".join(
                pauli_str[list(qubit_indices).index(idx)]
                for idx in non_repeating_indices
            )

            new_pauli_str = non_repeating_paulis + repeating_pauli_str
            new_qubit_indices = tuple(non_repeating_indices + repeating_indices)

        return new_pauli_str, new_qubit_indices, new_phase

    @property
    def _is_trivial(self) -> bool:
        """
        Returns `True` if the PauliOp only contains identity terms `'I'`.
        """
        return self.pauli_str == "I" * len(self.qubit_indices)

    @property
    def matrix(self):
        """
        Matrix representation of the Pauli Operator.
        """
        # Initialize matrix representation
        mat = PAULI_MAPPERS[self.pauli_str[0]]

        for pauli in self.pauli_str[1:]:
            mat = np.kron(mat, PAULI_MAPPERS[pauli])
        return mat

    def __len__(self):
        """
        Length of the Pauli term.
        """
        return len(self.qubit_indices)

    def __eq__(self, other_pauli_op):
        """
        Check whether two pauli_operators are equivalent, by comparing qubit indices and pauli strings.
        """
        tuple_1 = (self.qubit_indices, self.pauli_str, self.phase)
        tuple_2 = (
            other_pauli_op.qubit_indices,
            other_pauli_op.pauli_str,
            other_pauli_op.phase,
        )
        return tuple_1 == tuple_2

    def __copy__(self):
        """
        Create a new `PauliOp` by copying the current one.
        """
        copied_pauli_op = self.__class__.__new__(self.__class__)
        for attribute, value in vars(self).items():
            setattr(copied_pauli_op, attribute, value)
        return copied_pauli_op

    def __str__(self):
        """
        String representation of the Pauli Operator.
        """
        term_str = "".join(
            pauli_base + "_" + str({index})
            for pauli_base, index in zip(self.pauli_str, self.qubit_indices)
        )
        return term_str

    def __repr__(self):
        """
        String representation of the Pauli Operator object.
        """
        term_repr = f"PauliOp({self.pauli_str},{self.qubit_indices})"
        return term_repr

    def __mul__(self, other_pauli_op):
        """
        Multiply two Pauli Operators.

        Parameters
        ----------
        other_pauli_op: `PauliOp`
                The other Pauli Operator to be multiplied.

        Return
        ------
        new_pauli_op: `PauliOp`
                The resulting Pauli Operator after the multiplication.
        """
        assert isinstance(other_pauli_op, PauliOp), "Please specify a Pauli Operator"

        copied_current_pauli_op = self.__copy__()
        copied_current_pauli_op.__matmul__(other_pauli_op)

        return copied_current_pauli_op

    def __matmul__(self, other_pauli_op):
        """
        In-place Multiplication of Pauli Operators. Contract `other_pauli_op` into `self`.

        Parameters
        ----------
        other_pauli_op: `PauliOp`
                The Pauli Operator object to be multiplied.
        """
        assert isinstance(other_pauli_op, PauliOp), "Please specify a Pauli Operator"

        # Combined number of qubits
        n_qubits = max(max(self.qubit_indices), max(other_pauli_op.qubit_indices)) + 1

        self_pauli_str_list = list(self.pauli_str)
        other_pauli_str_list = list(other_pauli_op.pauli_str)

        # Fill pauli strings with identity operators for Pauli objects
        # for the number of strings to match the combined number of qubits
        for i in range(n_qubits):
            if i not in self.qubit_indices:
                self_pauli_str_list.insert(i, "I")
            if i not in other_pauli_op.qubit_indices:
                other_pauli_str_list.insert(i, "I")

        new_full_operator = ""
        new_phase = 1

        # Perform multiplication
        for idx in range(n_qubits):
            pauli_composition = self_pauli_str_list[idx] + other_pauli_str_list[idx]
            mult_phase = PAULI_PHASE_MAPPERS[pauli_composition]
            mult_pauli = PAULI_MULT_RULES[pauli_composition]

            new_full_operator += mult_pauli
            new_phase *= mult_phase

        self.qubit_indices = tuple(
            [idx for idx in range(n_qubits) if new_full_operator[idx] != "I"]
        )
        self.pauli_str = new_full_operator.replace("I", "")
        self.phase = new_phase

        return self

    @classmethod
    def X(cls, qubit_idx):
        """
        Pauli X operator.
        """
        return cls("X", (qubit_idx,))

    @classmethod
    def Y(cls, qubit_idx):
        """
        Pauli Y operator.
        """
        return cls("Y", (qubit_idx,))

    @classmethod
    def Z(cls, qubit_idx):
        """
        Pauli Z operator.
        """
        return cls("Z", (qubit_idx,))

    @classmethod
    def I(cls, qubit_idx):
        """
        Pauli identity operator.
        """
        return cls("I", (qubit_idx,))


class Hamiltonian:
    """
    General Hamiltonian class.

    Attributes
    ----------
    n_qubits: `int`
    terms: `List[PauliOp]`
    coeffs: `List[complex,float,int]`
    constant: `float`
    qubits_pairs: `List[PauliOp]`
    qubits_singles: `List[PauliOp]`
    single_qubit_coeffs: `List[float]`
    pair_qubit_coeffs: `List[float]`
    qureg
    expression
    hamiltonian_squared
    """

    def __init__(
        self,
        pauli_terms: List[PauliOp],
        coeffs: List[Union[complex, int, float]],
        constant: float,
        divide_into_singles_and_pairs: bool = True,
    ):
        """
        Parameters
        ----------
        pauli_terms: `List[PauliOp]`
            Set of terms in the Hamiltonian as PauliOp objects.
        coeffs: `List[Union[complex,float,int]]`
            Multiplicative coefficients for each Pauli term in the Hamiltonian.
        constant: `float`
            Constant term in the Hamiltonian.
        divide_into_singles_and_pairs: `bool`, optional
                Whether to divide the Hamiltonian into singles and pairs
        """
        assert len(pauli_terms) == len(
            coeffs
        ), "Number of Pauli terms in Hamiltonian should be same as number of coefficients"

        physical_qureg = []

        # Extract physical regiser from qubit indices
        for pauli_term in pauli_terms:
            if isinstance(pauli_term, PauliOp):
                physical_qureg.extend(pauli_term.qubit_indices)
            else:
                raise TypeError(
                    f"Pauli terms should be of type PauliOp and not {type(pauli_term)}"
                )
        physical_qureg = list(set(physical_qureg))

        # Number of qubits
        self.n_qubits = len(physical_qureg)

        # Extract qubit map if necessary
        need_remapping = False
        if physical_qureg != self.qureg:
            print(
                f"Qubits in the specified Hamiltonian are remapped to {self.qureg}."
                "Please specify the physical quantum register as a qubit layout argument in the backend"
            )
            need_remapping = True
            qubit_mapper = dict(zip(physical_qureg, self.qureg))

        self.terms = []
        self.coeffs = []
        self.constant = constant

        for term, coeff in zip(pauli_terms, coeffs):
            # Identity terms are added to the constant
            if term._is_trivial:
                self.constant += coeff

            # Remap terms if required
            else:
                if need_remapping:
                    new_indices = tuple(qubit_mapper[i] for i in term.qubit_indices)
                    pauli_str = term.pauli_str
                    self.terms.append(PauliOp(pauli_str, new_indices))
                else:
                    self.terms.append(term)

                # Update the coefficients with phase from Pauli Operators
                self.coeffs.append(coeff * term.phase)
                # after absorbing the phase in coeff, set the phase in term to 1
                term.phase = 1

        if divide_into_singles_and_pairs:
            self._divide_into_singles_pairs()

    @property
    def qureg(self):
        """
        List of qubits from 0 to n-1 in Hamiltonian.
        """
        return list(range(self.n_qubits))

    def _divide_into_singles_pairs(self):
        """
        Extract terms and coefficients for linear and quadratic terms in the Hamiltonian.
        """

        self.qubits_pairs = []
        self.qubits_singles = []
        self.single_qubit_coeffs = []
        self.pair_qubit_coeffs = []

        for term, coeff in zip(self.terms, self.coeffs):
            if len(term) == 1:
                self.qubits_singles.append(term)
                self.single_qubit_coeffs.append(coeff)
            elif len(term) == 2:
                self.qubits_pairs.append(term)
                self.pair_qubit_coeffs.append(coeff)
            else:
                raise NotImplementedError(
                    "Hamiltonian only supports Linear and Quadratic terms"
                )

    def __str__(self):
        """
        Return a string representation of the Hamiltonian.
        """
        hamil_str = ""
        for coeff, term in zip(self.coeffs, self.terms):
            hamil_str += str(np.round(coeff, 3)) + "*" + term.__str__() + " + "
        hamil_str += str(self.constant)
        return hamil_str

    def __len__(self):
        """
        Return the number of terms in the Hamiltonian.
        """
        return len(self.terms)

    @property
    def expression(self):
        """
        Generates a symbolic expression for the Hamiltonian.

        Returns
        -------
        hamiltonian_expression: `sympy.Symbol`
            Symbolic expression for the Hamiltonian.
        """

        # Generate expression
        hamiltonian_expression = Symbol(str(self.constant))
        for term, coeff in zip(self.terms, self.coeffs):
            hamiltonian_expression += Symbol(str(coeff) + term.__str__())
        return hamiltonian_expression

    # A function that outputs a dictionary of the Hamiltonian terms and coefficients
    def hamiltonian_dict(self, classical: bool = True):
        """
        Generates a dictionary of the Hamiltonian terms and coefficients.

        Parameters
        ----------
        classical: `bool`, optional
            If true, returns a dictionary containing only qubit indices as terms
            else returns a dictionary containing PauliOp objects as terms.

        Returns
        -------
        `dict`
            Dictionary of the Hamiltonian terms and coefficients.
        """
        hamiltonian_dict = {}
        for term, coeff in zip(self.terms, self.coeffs):
            if classical:
                hamiltonian_dict[tuple(term.qubit_indices)] = coeff
            else:
                hamiltonian_dict[term] = coeff
            # add the constant term
            hamiltonian_dict[()] = self.constant
        return hamiltonian_dict

    def __add__(self, other_hamiltonian):
        """
        Add two Hamiltonians in place updating `self`

        Parameters
        ----------
        other_hamiltonian: `Hamiltonian`
                The other Hamiltonian to be added
        """
        assert isinstance(other_hamiltonian, Hamiltonian)

        for other_term, other_coeff in zip(
            other_hamiltonian.terms, other_hamiltonian.coeffs
        ):
            if other_term in self.terms:
                self.coeffs[self.terms.index(other_term)] += other_coeff
            else:
                self.terms.append(other_term)
                self.coeffs.append(other_coeff)

    @property
    def hamiltonian_squared(self):
        """
        Compute the squared of the Hamiltonian, necessary for computing
        the error in expectation values.

        Returns
        -------
        hamil_squared: `Hamiltonian`
            Hamiltonian squared.
        """
        hamil_sq_terms = []
        hamil_sq_coeffs = []
        hamil_sq_constant = self.constant**2

        for i, term1 in enumerate(self.terms):
            for j, term2 in enumerate(self.terms):
                new_term = term1 * term2

                # If multiplication yields a constant add it to hamiltonian constant
                if new_term.pauli_str == "":
                    hamil_sq_constant += self.coeffs[i] * self.coeffs[j]

                # If it yields non-trivial term add it to list of terms
                else:
                    new_phase = new_term.phase
                    new_coeff = self.coeffs[i] * self.coeffs[j]
                    hamil_sq_terms.append(new_term)
                    hamil_sq_coeffs.append(new_coeff)

        hamil_sq_terms.extend(self.terms)
        hamil_sq_coeffs.extend([2 * self.constant * coeff for coeff in self.coeffs])

        hamil_squared = Hamiltonian(
            hamil_sq_terms,
            hamil_sq_coeffs,
            hamil_sq_constant,
            divide_into_singles_and_pairs=False,
        )
        return hamil_squared

    @classmethod
    def classical_hamiltonian(
        cls,
        terms: List[Union[Tuple, List]],
        coeffs: List[Union[float, int]],
        constant: float,
    ):
        """
        Generates a classical Hamiltonian from a list of terms, coefficients and constant.

        Parameters
        ----------
        terms: `List[tuple]` or `List[list]`
            Set of qubit indices for each term in the Hamiltonian.
        coeffs: `List[float]` or `List[int]`
            Coefficients associated with each term in the Hamiltonian
        constant: `float`
            Constant term in the Hamiltonian.

        Returns
        -------
        Hamiltonian:
            Classical Hamiltonian.
        """
        pauli_ops = []
        pauli_coeffs = []

        for term, coeff in zip(terms, coeffs):
            # Check coeffcient type
            if not isinstance(coeff, int) and not isinstance(coeff, float):
                raise ValueError(
                    "Classical Hamiltonians only support Integer or Float coefficients"
                )

            # Construct Hamiltonian terms from Pauli operators
            if len(term) == 2:
                pauli_ops.append(PauliOp("ZZ", term))
                pauli_coeffs.append(coeff)
            elif len(term) == 1:
                pauli_ops.append(PauliOp("Z", term))
                pauli_coeffs.append(coeff)
            elif len(term) == 0:
                constant += coeff
            else:
                raise ValueError("Hamiltonian only supports Linear and Quadratic terms")

        return cls(pauli_ops, pauli_coeffs, constant)

    @property
    def as_matrix(self):
        """
        Build sparse matrix of Hamiltonian. Note this includes self.constant value.

        Returns
        -------
        H_mat:
            sparse matrix of Hamiltonian.
        """

        if self.n_qubits > 20:
            raise ValueError("number of qubits exceeds maximum of 20")

        p_mat_dict = {
            "X": csr_matrix([[0, 1], [1, 0]]),
            "Y": csr_matrix([[0.0, -1j], [1j, 0.0]]),
            "Z": csr_matrix([[1, 0], [0, -1]]),
            "I": csr_matrix([[1, 0], [0, 1]]),
        }

        converter = lambda s: p_mat_dict[s]

        # vectorized function to map single qubit pauli strings to sparse matrix
        vfunc = np.vectorize(converter)

        base = np.array(["I" for _ in range(self.n_qubits)])

        H_mat = reduce(sparse_kron, vfunc(base)) * self.constant
        for P, coeff in zip(self.terms, self.coeffs):
            temp = base.copy()

            # replace single qubit pauli I in base term
            # with single qubit pauli operators according to qubit_indices and pauli_strs in P
            temp[np.array(P.qubit_indices)] = np.array(list(P.pauli_str))

            # take kronecker product of sparse list of matrices
            H_mat += reduce(sparse_kron, vfunc(temp)) * coeff

        return H_mat

################################################################################
# DICTIONARY MANIPULATION and SERIALIZATION
################################################################################
def delete_keys_from_dict(obj: Union[list, dict], keys_to_delete: List[str]):
    """
    Recursively delete all the keys keys_to_delete from a object (or list of dictionaries)
    Parameters
    ----------
    obj: dict or list[dict]
        dictionary or list of dictionaries from which we want to delete keys
    keys_to_delete: list
        list of keys to delete from the dictionaries

    Returns
    -------
    obj: dict or list[dict]
        dictionary or list of dictionaries from which we have deleted keys
    """
    if isinstance(obj, dict):
        for key in keys_to_delete:
            if key in obj:
                del obj[key]
        for key in obj:
            if isinstance(obj[key], dict):
                delete_keys_from_dict(obj[key], keys_to_delete)
            elif isinstance(obj[key], list):
                for item in obj[key]:
                    delete_keys_from_dict(item, keys_to_delete)
    elif isinstance(obj, list):
        for item in obj:
            delete_keys_from_dict(item, keys_to_delete)

    return obj


def convert2serialize(obj, complex_to_string: bool = False):
    """
    Recursively converts object to dictionary.

    Parameters
    ----------
    obj: object
        Object to convert to dictionary.
    complex_to_string: bool
        If True, convert complex numbers to string, so the result can be serialized to JSON.

    Returns
    -------
    dict: dict
        Dictionary representation of the object.
    """
    if isinstance(obj, dict):
        return {
            k: convert2serialize(v, complex_to_string)
            for k, v in obj.items()
            if v is not None
        }
    elif hasattr(obj, "_ast"):
        return convert2serialize(obj._ast(), complex_to_string)
    elif isinstance(obj, tuple):
        return tuple(
            convert2serialize(v, complex_to_string) for v in obj if v is not None
        )
    elif not isinstance(obj, str) and hasattr(obj, "__iter__"):
        return [convert2serialize(v, complex_to_string) for v in obj if v is not None]
    elif hasattr(obj, "__dict__"):
        return {
            k: convert2serialize(v, complex_to_string)
            for k, v in obj.__dict__.items()
            if not callable(v) and v is not None
        }
    elif complex_to_string and isinstance(obj, complex):
        return str(obj)
    else:
        return obj

###################################
from collections import defaultdict
from typing import List
import json
import numpy as np
import scipy

#from ..qaoa_components import Hamiltonian
#from ..utilities import delete_keys_from_dict, convert2serialize


class QUBO(object):
    """
    Creates an instance of Quadratic Unconstrained Binary Optimization (QUBO)
    class, which offers a way to encode optimization problems.

    Parameters
    ----------
    n: int
        The number of variables in the representation.
    terms: List[Tuple[int, ...],List]
        The different terms in the QUBO encoding, indicating the
        different interactions between variables.
    weights: List[float]
        The list of weights (or coefficients) corresponding to each
        interaction defined in `terms`.
    clean_terms_and_weights: bool
        Boolean indicating whether terms and weights can be cleaned


    Returns
    -------
        An instance of the Quadratic Unconstrained Binary Optimization (QUBO) class.
    """

    # Maximum number of terms allowed to enable the cleaning procedure
    TERMS_CLEANING_LIMIT = 5000

    def __init__(
        self,
        n,
        terms,
        weights,
        problem_instance: dict = {"problem_type": "generic_qubo"},
        clean_terms_and_weights=False,
    ):
        # check-type for terms and weights
        if not isinstance(terms, list) and not isinstance(terms, tuple):
            raise TypeError(
                "The input parameter terms must be of type of list or tuple"
            )

        if not isinstance(weights, list) and not isinstance(weights, tuple):
            raise TypeError(
                "The input parameter weights must be of type of list or tuple"
            )

        for each_entry in weights:
            if not isinstance(each_entry, float) and not isinstance(each_entry, int):
                raise TypeError(
                    "The elements in weights list must be of type float or int."
                )

        terms = list(terms)
        weights = list(weights)

        # Check that terms and weights have matching lengths
        if len(terms) != len(weights):
            raise ValueError("The number of terms and number of weights do not match")

        constant = 0
        try:
            constant_index = [i for i, term in enumerate(terms) if len(term) == 0][0]
            constant = weights.pop(constant_index)
            terms.pop(constant_index)
        except:
            pass

        # If the user wants to clean the terms and weights or if the number of
        # terms is not too big, we go through the cleaning process
        if clean_terms_and_weights or len(terms) <= QUBO.TERMS_CLEANING_LIMIT:
            self.terms, self.weights = QUBO.clean_terms_and_weights(terms, weights)
        else:
            self.terms, self.weights = terms, weights

        self.constant = constant
        self.n = n

        # attribute to store the problem instance, it will be checked
        # if it is json serializable in the __setattr__ method
        self.problem_instance = problem_instance

        # Initialize the metadata dictionary
        self.metadata = {}

    def __iter__(self):
        for key, value in self.__dict__.items():
            # remove "_" from the beginning of the key if it exists
            yield (key[1:] if key.startswith("_") else key, value)

    def __setattr__(self, __name, __value):
        # check if problem_instance is json serializable, also check if
        # metadata is json serializable
        if __name == "problem_instance" or __name == "metadata":
            try:
                _ = json.dumps(__value)
            except Exception as e:
                raise e

        super().__setattr__(__name, __value)

    @property
    def n(self):
        return self._n

    @n.setter
    def n(self, input_n):
        if not isinstance(input_n, int):
            raise TypeError(
                f"The input parameter, n, has to be of type int it is currently {type(input_n)}"
            )

        if input_n <= 0:
            raise TypeError(
                "The input parameter, n, must be a positive integer greater than 0"
            )

        self._n = input_n

    def set_metadata(self, metadata: dict = {}):
        """


        Parameters
        ----------
        metadata: dict
            The metadata of the problem. All keys and values will
            be stored in the metadata dictionary.
        """

        # update the metadata (it will be checked if it is json
        # serializable in the __setattr__ method)
        self.metadata = {**self.metadata, **metadata}

    def asdict(self, exclude_keys: List[str] = []):
        """
        Returns a dictionary containing the serialization of the class.

        Parameters
        ----------
        exclude_keys: List[str]


        Returns
        -------
            A dictionary containing the serialization of the class.
        """

        if exclude_keys == []:
            return convert2serialize(dict(self))
        else:
            return delete_keys_from_dict(
                obj=convert2serialize(dict(self)), keys_to_delete=exclude_keys
            )

    @staticmethod
    def from_dict(dict: dict, clean_terms_and_weights=False):
        """


        Parameters
        ----------
        dict: dict
            The dictionary containing the serialization of the QUBO object.
        clean_terms_and_weights: bool


        Returns
        -------
            A QUBO object.
        """

        # make a copy of the dictionary to avoid modifying the input
        dict = dict.copy()

        # extract the metadata
        metadata = dict.pop("metadata", {})

        # make a copy of the terms and weights to avoid modifying the input
        dict["terms"] = dict["terms"].copy()
        dict["weights"] = dict["weights"].copy()

        # add the constant term
        dict["terms"].append([])
        dict["weights"].append(dict.pop("constant", 0))

        # create the QUBO object
        qubo = QUBO(**dict, clean_terms_and_weights=clean_terms_and_weights)

        # add the metadata
        qubo.metadata = metadata.copy()

        # return the QUBO object
        return qubo

    @staticmethod
    def clean_terms_and_weights(terms, weights):
        """Goes through the terms and weights and group them when possible"""
        # List to record the terms as sets
        unique_terms = []

        # Will record the weight for the unique terms (note that since Sets are
        # unhashable in Python, we use a dict with integers for the keys, that
        # are mapped with the corresponding indices of terms from unique_terms)
        new_weights_for_terms = defaultdict(float)

        # We do one pass over terms and weights
        for term, weight in zip(terms, weights):
            # Convert the term to a set
            term_set = set(term)

            # If this term is not yet recorded, we add it to the list of unique
            # terms and we use that it is the last element to find its index
            if term_set not in unique_terms:
                unique_terms.append(term_set)
                term_index = len(unique_terms) - 1

            # Else if the term is alreaddy recorded, we just need to retrieve
            # its index in the unique_terms list
            else:
                term_index = unique_terms.index(term_set)

            # Update the weight in the dictionary using the retrieved index
            new_weights_for_terms[term_index] += weight

        # Return terms and weights, making sure to convert the terms back to lists
        return (
            [list(term) for term in unique_terms],
            list(new_weights_for_terms.values()),
        )

    @staticmethod
    def random_instance(n, density=0.5, format_m="coo", max_abs_value=100, **kwargs):
        seed = kwargs.get("seed", None)

        # Generate a random matrix (elements in [0, 1]) of type sparse
        random_matrix = scipy.sparse.rand(
            n, n, density=density, format=format_m, random_state=seed
        )

        # Retrieve the indices of non-zero elements of the matrix as list of tuples
        terms = np.transpose(random_matrix.nonzero())

        # Get the matrix entries in a list, but scale the elements and
        # make them centered at 0 by subtracting 0.5
        weights = max_abs_value * (random_matrix.data - 0.5)

        # Return the terms and weights, taking care of converting to the correct types
        return QUBO(n, [list(map(int, i)) for i in terms], [float(i) for i in weights])

    @staticmethod
    def convert_qubo_to_ising(n, qubo_terms, qubo_weights):
        """Convert QUBO terms and weights to their Ising equivalent"""
        ising_terms, ising_weights = [], []
        constant_term = 0
        linear_terms = np.zeros(n)

        # Process the given terms and weights
        for term, weight in zip(qubo_terms, qubo_weights):
            if len(term) == 2:
                u, v = term

                if u != v:
                    ising_terms.append([u, v])
                    ising_weights.append(weight / 4)
                else:
                    constant_term += weight / 4

                linear_terms[term[0]] -= weight / 4
                linear_terms[term[1]] -= weight / 4
                constant_term += weight / 4
            elif len(term) == 1:
                linear_terms[term[0]] -= weight / 2
                constant_term += weight / 2
            else:
                constant_term += weight

        for variable, linear_term in enumerate(linear_terms):
            ising_terms.append([variable])
            ising_weights.append(linear_term)

        ising_terms.append([])
        ising_weights.append(constant_term)
        return ising_terms, ising_weights

    @property
    def hamiltonian(self):
        """
        Returns the Hamiltonian of the problem.
        """
        return Hamiltonian.classical_hamiltonian(
            self.terms, self.weights, self.constant
        )
###############################
from collections import defaultdict
from typing import Union

import numpy as np

#from .qubo import QUBO


class FromDocplex2IsingModel(object):
    def __init__(
        self,
        model,
        multipliers: Union[float, list] = None,
        unbalanced_const: bool = False,
        strength_ineq: list = [0.1, 0.5],
    ):
        """
        Creates an instance to translate Docplex models to its Ising Model representation

        Parameters
        ----------
        model : Docplex model
            It is an object that has the mathematical expressions (cost function and
            inequality and Equality constraints) of an optimization problem in
            a binary representation.
        multipliters: [float, integer, list]
            The strength of the penalties of the cost function
        heuristic: bool
            If the method for the inequality constraints is used. This method
            implement a novel approach that do not required slack variables.
        strength_ineq: List[float, float]
            Lagrange multipliers of the penalization term using the unbalanced
            penalization method.
            For the unbalanced penalization => - \lambda_1 h(x) + \lambda_2 * h(x)**2
            where h(x) >= 0 is the inequality constraint.
            strength_ineq = [\lambda_1, \lambda_2]
            Usually \lambda_2 < \lambda_1. Please refer to the paper:
                Unbalanced penalization: A new approach to encode inequality constraints
                of combinatorial problems for quantum optimization algorithms
                https://arxiv.org/abs/2211.13914

        """
        # assign the docplex Model
        self.model = model.copy()
        self.model_name = model.name
        # save the index in a dict
        self.idx_terms = {}
        for x in self.model.iter_variables():
            self.idx_terms[x] = x.index
            if x.vartype.short_name != "binary":
                TypeError(f"Variable {x.vartype.short_name} is not allowed.")
        # if unbalanced constraint  approach
        self.unbalanced = unbalanced_const
        self.strength_ineq = strength_ineq
        # get doclex qubo and ising model
        self.qubo_docplex, self.ising_model = self.get_models(multipliers)

    def linear_expr(self, expr):
        """
        Adds linear expresions to the objective function stored in self.qubo_dict.

        Parameters
        ----------
        expr : model.objective_expr
            A docplex model attribute.

        """
        for x, weight in expr.get_linear_part().iter_terms():
            self.qubo_dict[(self.idx_terms[x],)] += weight

    def quadratic_expr(self, expr):
        """
        Adds quadratic terms to the objective function stored in self.qubo_dict.

        Parameters
        ----------
        expr : model.objective_expr
            A docplex model attribute.
        """

        # save the terms and coeffs of the quadratic part,
        # considering two index i and j
        for x, y, weight in expr.iter_quad_triplets():
            i = self.idx_terms[x]
            j = self.idx_terms[y]
            if i == j:  # if this is the term is  Z1**2 for example
                self.qubo_dict[(i,)] += weight
            else:
                self.qubo_dict[(i, j)] += weight

    @staticmethod
    def equality_to_penalty(expression, multiplier: Union[int, float]):
        """
        Add equality constraints to the cost function using the penality representation.
        The constraints should be linear.

        Parameters
        ----------
        expression : docplex.mp.linear.LinearExpr
            docplex equality constraint "expression == 0".
        multiplier : float
            Lagrange multiplier of the penalty

        Returns
        -------
        penalty : docplex.mp.quad.QuadExpr
            Penalty that will be added to the cost function.

        """
        penalty = multiplier * (expression) ** 2
        return penalty

    @staticmethod
    def bounds(linear_expression):
        """
        Generates the limits of a linear term

        Parameters
        ----------
        linear_exp : generator
            Iterable term with the quadratic terms of the cost function.

        Returns
        -------
        l_bound : float
            Lower bound of the quadratic term.
        u_bound : float
            Upper bound of the quadratic term
        """

        l_bound = (
            u_bound
        ) = linear_expression.constant  # Lower and upper bound of the constraint
        for term, coeff in linear_expression.iter_terms():
            l_bound += min(0, coeff)
            u_bound += max(0, coeff)

        return l_bound, u_bound

    @staticmethod
    def quadratic_bounds(iter_exp):
        """
        Generates the limits of the quadratic terms

        Parameters
        ----------
        iter_exp : generator
            Iterable term with the quadratic terms of the cost function.

        Returns
        -------
        l_bound : float
            Lower bound of the quadratic term.
        u_bound : float
            Upper bound of the quadratic term

        """
        l_bound = 0
        u_bound = 0
        for z1, z2, coeff in iter_exp:
            l_bound += min(0, coeff)
            u_bound += max(0, coeff)
        return l_bound, u_bound

    def inequality_to_equality(self, constraint):
        """
        Transform inequality contraints into equality constriants using
        slack variables.

        Parameters
        ----------
        constraint : docplex.mp.constr.LinearConstraint
            DESCRIPTION.

        Returns
        -------
        new_exp : docplex.mp.linear.LinearExpr
            The equality constraint representation of the inequality constraint.

        """

        if constraint.sense_string == "LE":  # Less or equal inequality constraint
            new_exp = constraint.get_right_expr() + -1 * constraint.get_left_expr()
        elif constraint.sense_string == "GE":  # Great or equal inequality constriant
            new_exp = constraint.get_left_expr() + -1 * constraint.get_right_expr()
        else:
            raise AttributeError(
                f"It is not possible to implement constraint {constraint.sense_string}."
            )

        lower_bound, upper_bound = self.bounds(new_exp)
        slack_lim = upper_bound  # Slack var limit

        if slack_lim > 0:
            sign = -1
        else:
            sign = 1
        # Create the slack variables to represent valid terms in the inequality
        n_slack = int(np.ceil(np.log2(abs(slack_lim + 1))))
        if n_slack > 0:
            slack_vars = self.model.binary_var_list(
                n_slack, name=f"slack_{constraint.name}"
            )
            for x in slack_vars:
                self.idx_terms[x] = x.index

            for nn, var in enumerate(slack_vars[:-1]):
                new_exp += sign * (2**nn) * var

            new_exp += (
                sign * (slack_lim - 2 ** (n_slack - 1) + 1) * slack_vars[-1]
            )  # restrict the last term to fit the upper bound

        return new_exp

    def inequality_to_unbalanced_penalty(self, constraint):
        """
        Inequality constraint based on an unbalanced penality function described in
        detail in the paper: https://arxiv.org/abs/2211.13914

        Parameters
        ----------
        constraint : DOcplex inequality constraint
            Inequality constraints in a DOcplex format.

        Returns
        -------
        penalty : DOcplex term
            Quadratic programing penalization term.

        """
        if constraint.sense_string == "LE":  # Less or equal inequality constraint
            new_exp = constraint.get_right_expr() + -1 * constraint.get_left_expr()
        elif constraint.sense_string == "GE":  # Great or equal inequality constriant
            new_exp = constraint.get_left_expr() + -1 * constraint.get_right_expr()
        else:
            raise AttributeError(
                f"It is not possible to implement constraint {constraint.sense_string}."
            )
        strength = self.strength_ineq
        penalty = -strength[0] * new_exp + strength[1] * new_exp**2
        return penalty

    def multipliers_generators(self):
        """
        Penality term size adapter, this is the Lagrange multiplier of the cost
        function penalties for every constraint if the multiplier is not indicated
        by the user.

        Returns
        -------
        float
            the multiplier resized by the cost function limits.

        """
        cost_func = self.model.objective_expr
        l_bound_linear, u_bound_linear = self.bounds(cost_func.get_linear_part())
        l_bound_quad, u_bound_quad = self.quadratic_bounds(
            cost_func.iter_quad_triplets()
        )
        return 1.0 + (u_bound_linear - l_bound_linear) + (u_bound_quad - l_bound_quad)

    def linear_constraints(self, multipliers=None) -> None:
        """
        Adds the constraints of the problem to the objective function.

        Parameters
        ----------
        multiplier : List
            For each constraint a multiplier, if None it automatically is selected.

        Returns
        -------
        None.

        """

        constraints_list = list(self.model.iter_linear_constraints())
        n_constraints = len(constraints_list)

        if (
            multipliers is None
        ):  # Default penalties are choosen from the bounds of the objective func.
            multipliers = n_constraints * [self.multipliers_generators()]

        elif np.isscalar(multipliers):
            multipliers = n_constraints * [multipliers]

        elif type(multipliers) not in [list, np.ndarray]:
            raise TypeError(f"{type(multipliers)} is not a accepted format")

        for cn, constraint in enumerate(constraints_list):
            if (
                constraint.sense_string == "EQ"
            ):  # Equality constraint added as a penalty.
                left_exp = constraint.get_left_expr()
                right_exp = constraint.get_right_expr()
                expression = left_exp + -1 * right_exp
                penalty = self.equality_to_penalty(expression, multipliers[cn])
            elif constraint.sense_string in [
                "LE",
                "GE",
            ]:  # Inequality constraint added as a penalty with additional slack variables.
                constraint.name = f"C{cn}"
                if self.unbalanced:
                    penalty = self.inequality_to_unbalanced_penalty(constraint)
                else:
                    ineq2eq = self.inequality_to_equality(constraint)
                    penalty = self.equality_to_penalty(ineq2eq, multipliers[cn])
            else:
                raise TypeError("This is not a valid constraint.")

            self.linear_expr(penalty)
            self.quadratic_expr(penalty)
            self.constant += penalty.constant
            self.objective_qubo += penalty

    @staticmethod
    def qubo_to_ising(n_variables, qubo_terms, qubo_weights):
        """
        Converts the terms and weights in QUBO representation ([0,1])
        to the Ising representation ([-1, 1]).

        Parameters
        ----------
        n_variables : int
            number of variables.
        qubo_terms : List
            List of QUBO variables.
        qubo_weights : List
            coefficients of the variables


        Returns
        -------
        Ising Model stored on QUBO class

        """
        ising_terms, ising_weights = [], []
        linear_terms = np.zeros(n_variables)

        constant_term = 0
        # Process the given terms and weights
        for weight, term in zip(qubo_weights, qubo_terms):
            if len(term) == 2:
                u, v = term

                if u != v:
                    ising_terms.append([u, v])
                    ising_weights.append(weight / 4)
                else:
                    constant_term += weight / 4

                linear_terms[term[0]] -= weight / 4
                linear_terms[term[1]] -= weight / 4
                constant_term += weight / 4
            elif len(term) == 1:
                linear_terms[term[0]] -= weight / 2
                constant_term += weight / 2
            elif len(term) == 0:
                constant_term += weight
            else:
                raise TypeError(f"Term {term} is not recognized!")

        for variable, linear_term in enumerate(linear_terms):
            ising_terms.append([variable])
            ising_weights.append(linear_term)

        ising_terms.append([])
        ising_weights.append(constant_term)

        return QUBO(n_variables, ising_terms, ising_weights)

    def get_models(self, multipliers: Union[float, list] = None):
        """
        Creates a QUBO docplex model, QUBO dict OQ model, and an Ising Model form
        a Docplex quadratic program.

        Parameters
        ----------
        model : Docplex model
            It is an object that has the mathematical expressions (Cost function,
            Inequality and Equality constraints) of an optimization problem.

        Returns
        -------
        qubo_docplex, ising_model


        """
        # save a dictionary with the qubo information
        self.qubo_dict = defaultdict(float)

        # objective sense
        if self.model.objective_sense.is_minimize():
            # If it is minimized
            self.objective_expr = self.model.objective_expr
        else:
            # If it is maximized, multiplied by -1 to minimize.
            self.objective_expr = -1 * self.model.objective_expr

        # Objective QUBO
        self.objective_qubo = self.objective_expr
        # Obtain the constant from the model
        self.constant = self.objective_expr.constant

        # Save the terms and coeffs from the linear part
        self.linear_expr(self.objective_expr)

        # Save the terms and coeffs from the quadratic part
        self.quadratic_expr(self.objective_expr)

        # Add the linear constraints into the qubo
        self.linear_constraints(multipliers=multipliers)

        terms = list(self.qubo_dict.keys()) + [
            []
        ]  # The right term is for adding the constant part of the QUBO

        weights = list(self.qubo_dict.values()) + [self.constant]

        n_variables = self.model.number_of_variables
        # QUBO docplex
        qubo_docplex = self.model.copy()
        qubo_docplex.name = self.model_name
        qubo_docplex.clear_constraints()
        qubo_docplex.remove_objective()
        qubo_docplex.minimize(self.objective_qubo)
        # Ising Hamiltonian of the QUBO
        ising_model = self.qubo_to_ising(n_variables, terms, weights)

        return qubo_docplex, ising_model
